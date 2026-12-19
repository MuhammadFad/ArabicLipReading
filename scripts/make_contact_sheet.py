"""Contact sheet of mouth crops: one middle frame from each of N random clips of a word (labelled with clip id).

    python -X utf8 scripts/make_contact_sheet.py --word إن --split train --n 16 --out reports/contact_sheet_word.png
Rows show 3 frames per clip (first, middle, last) when --frames 3.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="C:/lrwar/processed")
    ap.add_argument("--word", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = sorted((Path(a.root) / a.split / a.word).glob("*.npz"))
    random.Random(a.seed).shuffle(files)
    files = files[:a.n]
    tiles = []
    for f in files:
        d = np.load(f)["data"]
        idx = np.linspace(0, len(d) - 1, a.frames + 2)[1:-1].round().astype(int) if a.frames > 1 else [len(d) // 2]
        t = np.concatenate([d[i] for i in idx], axis=1)
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.putText(t, f.stem.split("_")[0], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        t = cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        tiles.append(t)
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + a.cols], axis=1) for i in range(0, len(tiles), a.cols)]
    sheet = np.concatenate(rows, axis=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", sheet)
    Path(a.out).write_bytes(buf.tobytes())  # imencode+write: safe for non-ascii paths
    print(f"{len(files)} clips -> {a.out} {sheet.shape}")


if __name__ == "__main__":
    main()
