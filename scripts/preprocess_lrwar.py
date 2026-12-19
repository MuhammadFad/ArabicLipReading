"""Resumable LRW-AR preprocessing: 96x96 grayscale mouth crops (.npz) + 16 kHz mono wav per clip.

    python -X utf8 scripts/preprocess_lrwar.py --words إن            # one word (test run)
    python -X utf8 scripts/preprocess_lrwar.py                       # everything

Output: <out>/<split>/<word>/<clip>.npz   (data: uint8 [T,96,96], landmarks: int16 [T,68,2])
        <out>/<split>/<word>/<clip>.wav
        <out>/preprocess_log.jsonl  one line per processed clip (n_detected faces etc.)
        <out>/failures.log          one line per failed clip
A clip is "done" when both the .npz and .wav exist; unfinished work is re-done on restart.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PATH"] = str(Path(sys.executable).parent / "Library" / "bin") + os.pathsep + os.environ["PATH"]

_cropper = None


def _init(upsample):
    global _cropper
    from src.mouth_crop import MouthCropper
    _cropper = MouthCropper(upsample=upsample)


def _work(job):
    split, word, mp4, out_dir = job
    stem = Path(mp4).stem
    d = Path(out_dir) / split / word
    d.mkdir(parents=True, exist_ok=True)
    npz, wav = d / f"{stem}.npz", d / f"{stem}.wav"
    t0 = time.time()
    try:
        if not npz.exists():
            crops, lm, n_det, n = _cropper.process_video(mp4)
            tmp = d / f"{stem}.tmp.npz"
            np.savez_compressed(tmp, data=crops, landmarks=lm)
            os.replace(tmp, npz)
        else:
            n_det = n = None
        if not wav.exists():
            tmp = d / f"{stem}.tmp.wav"
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000",
                                "-f", "wav", str(tmp)], capture_output=True, text=True)
            if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 100:
                raise RuntimeError("ffmpeg failed: " + r.stderr.strip()[:300])
            os.replace(tmp, wav)
        return dict(ok=True, split=split, word=word, clip=stem, n_frames=n, n_detected=n_det, sec=round(time.time() - t0, 2))
    except Exception as e:  # noqa
        return dict(ok=False, split=split, word=word, clip=stem, err=f"{type(e).__name__}: {e}",
                    tb=traceback.format_exc(limit=3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "LRW-AR" / "LRW-AR"))
    ap.add_argument("--out", default="C:/lrwar/processed")
    ap.add_argument("--words", nargs="*", help="only these word folders")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--upsample", type=int, default=1, help="dlib detector upsampling (repo default 1)")
    ap.add_argument("--limit", type=int, help="process only first N clips (debug)")
    ap.add_argument("--max-fail-rate", type=float, default=0.02, help="abort if exceeded (after 200 clips)")
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in a.splits:
        for wd in sorted((data / s).iterdir()):
            if a.words and wd.name not in a.words:
                continue
            for mp4 in sorted(wd.glob("*.mp4")):
                if (out / s / wd.name / f"{mp4.stem}.npz").exists() and (out / s / wd.name / f"{mp4.stem}.wav").exists():
                    continue
                jobs.append((s, wd.name, str(mp4), str(out)))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} clips to process ({a.workers} workers) -> {out}", flush=True)
    if not jobs:
        return 0
    n_ok = n_fail = 0
    t0 = time.time()
    with open(out / "preprocess_log.jsonl", "a", encoding="utf-8") as log, \
            open(out / "failures.log", "a", encoding="utf-8") as fail, \
            mp.Pool(a.workers, initializer=_init, initargs=(a.upsample,)) as pool:
        bar = tqdm(pool.imap_unordered(_work, jobs, chunksize=4), total=len(jobs), desc="preprocess")
        for r in bar:
            if r["ok"]:
                n_ok += 1
                log.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                n_fail += 1
                fail.write(json.dumps(r, ensure_ascii=False) + "\n"); fail.flush()
            bar.set_postfix(ok=n_ok, fail=n_fail)
            if n_ok + n_fail >= 200 and n_fail / (n_ok + n_fail) > a.max_fail_rate:
                print(f"\nABORT: failure rate {n_fail}/{n_ok + n_fail} exceeds {a.max_fail_rate:.0%}; see {out/'failures.log'}", flush=True)
                pool.terminate()
                return 2
    print(f"done: ok={n_ok} fail={n_fail} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
