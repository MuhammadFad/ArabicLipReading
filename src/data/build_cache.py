"""Build the fixed-window training cache (run once; ~5 GB).

    python -X utf8 -m src.data.build_cache [--workers 12]

Keeps only clips whose CSV contains the target word exactly once (same rule as the official LRW-AR loader)
and logs how many were dropped. For every kept clip it stores, in <cache_root>/:
  frames.npy    uint8 [N, 29, 96, 96]  mouth crops, 25 fps window centred on the word (src/data/windowing.py)
  audio.npy     int16 [N, 18560]       16 kHz audio over the same window (29 x 640 samples)
  boundary.npy  uint8 [N, 29]          1 while the word is spoken
  index.csv     one row per cache row: clip key (word/stem), label, official split, fps, times, padding, has_audio
  cache_info.json
"""
import argparse
import csv
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.boundaries import read_target_times
from src.common import load_labels, load_paths, save_json
from src.data.windowing import SAMPLES_PER_FRAME, T_WIN, window_audio, window_frames


def scan(paths):
    raw = paths["raw_root"]
    items = []
    for split in ["train", "val", "test"]:
        for wd in sorted((raw / split).iterdir()):
            for mp4 in sorted(wd.glob("*.mp4")):
                items.append((split, wd.name, mp4.stem))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--paths", default=None)
    a = ap.parse_args()
    paths = load_paths(a.paths)
    raw, proc, out = paths["raw_root"], paths["processed_root"], paths["cache_root"]
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(paths)
    lab_idx = {w: i for i, w in enumerate(labels)}
    t0 = time.time()

    items = scan(paths)
    # pass 1: annotation filter (cheap)
    kept, dropped = [], {"zero": 0, "multiple": 0, "by_split": {}}
    for split, word, stem in items:
        times = read_target_times(raw / split / word / f"{stem}.csv", stem.split("_")[-1])
        if len(times) == 1:
            kept.append((split, word, stem, times[0]))
        else:
            dropped["zero" if not times else "multiple"] += 1
            dropped["by_split"][split] = dropped["by_split"].get(split, 0) + 1
    N = len(kept)
    print(f"{len(items)} clips, kept {N}, dropped {len(items) - N} (target word not exactly once): {dropped}")

    frames = np.lib.format.open_memmap(out / "frames.tmp.npy", mode="w+", dtype=np.uint8, shape=(N, T_WIN, 96, 96))
    audio = np.lib.format.open_memmap(out / "audio.tmp.npy", mode="w+", dtype=np.int16, shape=(N, T_WIN * SAMPLES_PER_FRAME))
    bound = np.zeros((N, T_WIN), np.uint8)
    rows = [None] * N

    def work(i):
        split, word, stem, (start, end) = kept[i]
        crops = np.load(proc / split / word / f"{stem}.npz")["data"]
        cap = cv2.VideoCapture(str(raw / split / word / f"{stem}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        k, src, valid, b = window_frames(len(crops), fps, start, end)
        frames[i] = crops[src]
        bound[i] = b
        with wave.open(str(proc / split / word / f"{stem}.wav")) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1
            wav = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        audio[i] = window_audio(wav, int(k[0]))
        has_audio = int(len(wav) > 0 and np.abs(wav).max() > 0)
        rows[i] = dict(i=i, clip=f"{word}/{stem}", word=word, label=lab_idx[word], official_split=split,
                       n_src_frames=len(crops), fps=round(fps, 3), start=start, end=end, k0=int(k[0]),
                       n_pad=int((~valid).sum()), n_boundary=int(b.sum()), has_audio=has_audio,
                       wav_samples=len(wav))

    with ThreadPoolExecutor(a.workers) as ex:
        list(tqdm(ex.map(work, range(N)), total=N, desc="cache"))
    frames.flush(); audio.flush()
    del frames, audio
    for n in ["frames", "audio"]:
        (out / f"{n}.tmp.npy").replace(out / f"{n}.npy")
    np.save(out / "boundary.npy", bound)
    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    fps_arr = np.array([r["fps"] for r in rows])
    info = dict(total_clips=len(items), kept=N, dropped=len(items) - N, dropped_detail=dropped,
                window_frames=T_WIN, fps=25, audio_samples=T_WIN * SAMPLES_PER_FRAME,
                resampled_non25fps_clips=int((np.round(fps_arr, 2) != 25.0).sum()),
                clips_with_padding=int(sum(r["n_pad"] > 0 for r in rows)),
                padded_frames_total=int(sum(r["n_pad"] for r in rows)),
                clips_without_audio=int(sum(r["has_audio"] == 0 for r in rows)),
                kept_by_split={s: sum(r["official_split"] == s for r in rows) for s in ["train", "val", "test"]},
                labels=len(labels), seconds=round(time.time() - t0, 1))
    save_json(info, out / "cache_info.json")
    (out / "sorted_labels.txt").write_text("\n".join(labels), encoding="utf-8")  # cache is self-contained (Colab)
    print(info)


if __name__ == "__main__":
    main()
