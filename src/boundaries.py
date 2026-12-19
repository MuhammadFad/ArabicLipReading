"""Per-frame word-boundary indicator vectors for LRW-AR clips (one entry per native video frame).

Convention (documented because it is a choice): video frame i (0-based) at fps=25 covers the time
span [i/fps, (i+1)/fps). It is marked 1 iff the *centre* of that span, (i+0.5)/fps, lies inside the
annotated word interval [start, end). If that leaves no frame marked (word shorter than one frame
or fully outside the clip), the single frame containing the word's midpoint (clipped to the clip)
is marked, so every vector has at least one 1.

Note: this differs from the English-LRW boundary of Ma et al., which assumes the word is centred in
the clip and uses only its duration (dataset.py::_get_boundary). Here we use the real annotated times.

CSV format (header: conf,end,start,word); the target word is taken from the clip filename
(`<id>_<word>`), exactly as the official LRW-AR loader does. Only clips whose CSV contains the
target word exactly once have unambiguous times; others are skipped (see build_all).

CLI:  python -X utf8 -m src.boundaries --raw LRW-AR/LRW-AR --processed C:/lrwar/processed
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

FPS = 25.0  # default; ~5% of LRW-AR clips are 29.97/30/23.98 fps, so build_all uses each clip's real fps


def boundary_vector(start: float, end: float, n_frames: int, fps: float = FPS) -> np.ndarray:
    """Binary uint8 vector of length n_frames, 1 while the word is spoken."""
    if end <= start:
        raise ValueError(f"end ({end}) must be > start ({start})")
    centres = (np.arange(n_frames) + 0.5) / fps
    v = ((centres >= start) & (centres < end)).astype(np.uint8)
    if v.sum() == 0 and n_frames > 0:
        mid = (start + end) / 2
        v[min(max(int(mid * fps), 0), n_frames - 1)] = 1
    return v


def read_target_times(csv_path, label):
    """-> list of (start, end) for every row whose word equals `label` exactly (header row included
    in the scan like the official loader, it never matches). Columns: conf,end,start,word."""
    out = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 4 and row[3] == label:
                out.append((float(row[2]), float(row[1])))
    return out


def build_all(raw_root: Path, proc_root: Path):
    """Write <clip>.boundary.npy next to every processed crop file. Returns manifest rows."""
    manifest = []
    for npz in sorted(proc_root.glob("*/*/*.npz")):
        split, word, stem = npz.parent.parent.name, npz.parent.name, npz.stem
        label = stem.split("_")[-1]
        csv_path = raw_root / split / word / f"{stem}.csv"
        n_frames = int(np.load(npz)["data"].shape[0])
        cap = cv2.VideoCapture(str(raw_root / split / word / f"{stem}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        cap.release()
        times = read_target_times(csv_path, label) if csv_path.exists() else []
        row = dict(split=split, word=word, clip=stem, n_frames=n_frames, fps=round(fps, 3), n_target_rows=len(times))
        if len(times) == 1:
            s, e = times[0]
            v = boundary_vector(s, e, n_frames, fps)
            np.save(npz.with_suffix(".boundary.npy"), v)
            row.update(start=s, end=e, n_ones=int(v.sum()), first=int(v.argmax()), last=int(len(v) - 1 - v[::-1].argmax()))
        manifest.append(row)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="LRW-AR/LRW-AR")
    ap.add_argument("--processed", default="C:/lrwar/processed")
    a = ap.parse_args()
    m = build_all(Path(a.raw), Path(a.processed))
    out = Path(a.processed) / "boundary_manifest.csv"
    cols = ["split", "word", "clip", "n_frames", "fps", "n_target_rows", "start", "end", "n_ones", "first", "last"]
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(m)
    done = [r for r in m if "n_ones" in r]
    print(json.dumps(dict(clips=len(m), vectors_written=len(done), skipped_not_exactly_once=len(m) - len(done),
                          mean_ones=float(np.mean([r["n_ones"] for r in done])) if done else None), indent=1))


if __name__ == "__main__":
    main()
