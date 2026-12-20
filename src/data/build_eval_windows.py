"""Timestamp-free evaluation windows for the VAL split (Pilot C, part 2). Does not touch the training cache.

    python -X utf8 -m src.data.build_eval_windows                               # official val (default, as before)
    python -X utf8 -m src.data.build_eval_windows --split official --part test  # for src.eval_test only
    python -X utf8 -m src.data.build_eval_windows --split speaker --part test

Default (official val) writes <cache_root>/../cache_eval/ (or paths `eval_cache_root`) exactly as before. Any other
split/part writes the same files to <cache_eval>/<split>_<part>/, with rows.npy instead of val_rows.npy; the
assumed span is then the mean start/end over THAT split's train part. Building windows evaluates nothing.
  val_rows.npy                 int64 [N]          cache rows of the official val clips (same order everywhere)
  fixed_centre_frames.npy      uint8 [N,29,96,96] 29-frame 25 fps window centred on the CLIP centre (n_src/fps/2),
                                                  CSV word times ignored for placement
  full_clip_frames.npy         uint8 [N,32,96,96] every 25 fps frame of the clip (T = round(dur*25) = 29..32),
                                                  zero-padded to 32; use full_clip_T to cut
  full_clip_T.npy              int64 [N]
  boundary_<window>_<bmode>.npy uint8 [N,T]       window in {word_centred, fixed_centre, full_clip}
                                                  bmode true  = from the clip's CSV word start/end
                                                  bmode fixed = from ONE assumed span for every clip: the mean
                                                                start / end over the official TRAIN split
  info.json
word_centred frames are the existing training cache frames (cache_root/frames.npy), unchanged.
Frame selection and the boundary rule are the same as src/data/windowing.py (timestamp resampling to 25 fps,
edge-frame padding, frame-centre boundary rule).
"""
import csv
import time

import numpy as np

from src.common import load_paths, save_json
from src.data.windowing import FPS, T_WIN

T_FULL_MAX = 32


def eval_cache_dir(paths):
    return paths.get("eval_cache_root") or (paths["cache_root"].parent / "cache_eval")


def boundary(k, start, end):
    t_mid = (np.asarray(k) + 0.5) / FPS
    b = ((t_mid >= start) & (t_mid < end)).astype(np.uint8)
    if b.sum() == 0:  # same rule as windowing.window_frames
        b[np.argmin(np.abs(t_mid - 0.5 * (start + end)))] = 1
    return b


def src_of(k, fps_src, n_src):
    s = np.floor((np.asarray(k) + 0.5) / FPS * fps_src).astype(np.int64)
    return np.clip(s, 0, n_src - 1), (s >= 0) & (s < n_src)


def window_dir(paths, split="official", part="val"):
    """Where the eval windows of one split/part live (official val = the original location)."""
    d = eval_cache_dir(paths)
    return d if (split, part) == ("official", "val") else d / f"{split}_{part}"


def rows_file(split="official", part="val"):
    return "val_rows.npy" if (split, part) == ("official", "val") else "rows.npy"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["official", "speaker"], default="official")
    ap.add_argument("--part", choices=["val", "test"], default="val")
    a = ap.parse_args()
    paths = load_paths()
    out = window_dir(paths, a.split, a.part); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if a.split == "official":
        assign = {r["clip"]: r["official_split"] for r in rows}
    else:
        with open(paths["splits_root"] / "split_speaker_independent.csv", encoding="utf-8-sig") as f:
            assign = {r["clip"]: r["split"] for r in csv.DictReader(f)}
    tr = [r for r in rows if assign[r["clip"]] == "train"]
    span = (float(np.mean([float(r["start"]) for r in tr])), float(np.mean([float(r["end"]) for r in tr])))
    va = [r for r in rows if assign[r["clip"]] == a.part]
    N = len(va)
    vrows = np.array([int(r["i"]) for r in va], np.int64)
    cache = np.load(paths["cache_root"] / "frames.npy", mmap_mode="r")
    proc = paths["processed_root"]
    fc = np.zeros((N, T_WIN, 96, 96), np.uint8)
    ff = np.zeros((N, T_FULL_MAX, 96, 96), np.uint8)
    fT = np.zeros(N, np.int64)
    B = {f"{w}_{m}": np.zeros((N, T_FULL_MAX if w == "full_clip" else T_WIN), np.uint8)
         for w in ("word_centred", "fixed_centre", "full_clip") for m in ("true", "fixed")}
    n_pad_fc = n_pad_full = 0
    for j, r in enumerate(va):
        split, (word, stem) = r["official_split"], r["clip"].split("/")
        crops = np.load(proc / split / word / f"{stem}.npz")["data"]
        n_src, fps = len(crops), float(r["fps"])
        if n_src != int(r["n_src_frames"]):
            raise SystemExit(f"{r['clip']}: {n_src} frames in processed npz but {r['n_src_frames']} in index.csv")
        start, end = float(r["start"]), float(r["end"])
        # word_centred: the cache window (k0 .. k0+28); check the frames really are the cache's
        k = int(r["k0"]) + np.arange(T_WIN)
        s, _ = src_of(k, fps, n_src)
        if j < 50 and not np.array_equal(crops[s], cache[vrows[j]]):
            raise SystemExit(f"{r['clip']}: recomputed word_centred window != cache frames (windowing mismatch)")
        B["word_centred_true"][j] = boundary(k, start, end)
        B["word_centred_fixed"][j] = boundary(k, *span)
        # fixed_centre: same 29-frame rule as windowing.window_frames, centred on the clip centre
        dur = n_src / fps
        kc = int(np.floor(dur / 2 * FPS))
        k = np.arange(T_WIN) + kc - T_WIN // 2
        s, valid = src_of(k, fps, n_src)
        fc[j] = crops[s]; n_pad_fc += int((~valid).sum())
        B["fixed_centre_true"][j] = boundary(k, start, end)
        B["fixed_centre_fixed"][j] = boundary(k, *span)
        # full clip: every 25 fps frame of the clip
        T = int(round(dur * FPS))
        if not (1 <= T <= T_FULL_MAX):
            raise SystemExit(f"{r['clip']}: full-clip length {T} outside 1..{T_FULL_MAX}")
        k = np.arange(T)
        s, valid = src_of(k, fps, n_src)
        ff[j, :T] = crops[s]; fT[j] = T; n_pad_full += int((~valid).sum())
        B["full_clip_true"][j, :T] = boundary(k, start, end)
        B["full_clip_fixed"][j, :T] = boundary(k, *span)
    np.save(out / rows_file(a.split, a.part), vrows)
    np.save(out / "fixed_centre_frames.npy", fc)
    np.save(out / "full_clip_frames.npy", ff)
    np.save(out / "full_clip_T.npy", fT)
    for k_, v in B.items():
        np.save(out / f"boundary_{k_}.npy", v)
    # sanity: word_centred_true must equal the training cache's boundary vectors
    cb = np.load(paths["cache_root"] / "boundary.npy")[vrows]
    same = bool(np.array_equal(cb, B["word_centred_true"]))
    off = np.array([(float(r["start"]) + float(r["end"])) / 2 - int(r["n_src_frames"]) / float(r["fps"]) / 2 for r in va])
    cover = lambda w: float(np.mean([B[f"{w}_true"][j].sum() / max(1, ((float(r['end']) - float(r['start'])) * FPS))
                                     for j, r in enumerate(va)]))
    info = dict(split=a.split, part=a.part, n_val=N, n=N,
                assumed_span_from_train=dict(start=span[0], end=span[1], n_train=len(tr)),
                word_centred_true_equals_training_cache=same,
                fixed_centre_padded_frames=n_pad_fc, full_clip_padded_frames=n_pad_full,
                full_clip_T_counts={int(t): int((fT == t).sum()) for t in np.unique(fT)},
                word_centre_minus_clip_centre_sec=dict(mean=float(off.mean()), sd=float(off.std()),
                                                       abs_gt_0p2=int((np.abs(off) > 0.2).sum())),
                fixed_centre_true_word_coverage=cover("fixed_centre"),
                agreement_true_vs_fixed_boundary={w: float((B[f"{w}_true"] == B[f"{w}_fixed"]).mean())
                                                  for w in ("word_centred", "fixed_centre")},
                seconds=round(time.time() - t0, 1))
    save_json(info, out / "info.json")
    print(info)
    if not same:
        raise SystemExit("word_centred_true boundaries differ from the training cache: check before evaluating")


if __name__ == "__main__":
    main()
