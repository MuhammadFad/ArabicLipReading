"""Full-clip eval frames for the CV pool (official TRAIN + VAL, never test), stored compactly for src.cv.

    python -X utf8 -m src.data.build_cv_windows          # needs processed_root (laptop); ~0.5 GB output

The full clip (every 25 fps frame, T = round(dur*25) = 29..32) and the training-cache window (29 frames from k0,
same 25 fps grid, same source-frame rule) share their frames wherever they overlap, so only the frames OUTSIDE the
cache window are stored; src.cv rebuilds the full clip as cache frames + these extra frames.
Writes <cache_eval>/official_trainval/:
  rows.npy           int64 [N]      cache rows of the official train+val clips (index order)
  full_clip_T.npy    int64 [N]
  extra_offsets.npy  int64 [N+1]    clip j's extra frames are extra_frames[off[j]:off[j+1]], in time order
  extra_k.npy        int16 [M]      their 25 fps frame index k (0..T-1)
  extra_frames.npy   uint8 [M,96,96]
  info.json
Check: the rebuilt full clips of the official VAL rows must equal cache_eval/full_clip_frames.npy (built by
src.data.build_eval_windows) byte for byte, and the first 200 rows are compared with a direct full-clip build.
Building windows evaluates nothing. Boundaries are not stored: src.cv computes them per fold from index.csv (the
average span depends on the fold's training rows).
"""
import csv
import time

import numpy as np

from src.common import load_paths, save_json
from src.data.build_eval_windows import T_FULL_MAX, eval_cache_dir, src_of
from src.data.windowing import FPS, T_WIN

PART = "official_trainval"


def cv_window_dir(paths):
    return eval_cache_dir(paths) / PART


def full_clip_k(r):
    n_src, fps = int(r["n_src_frames"]), float(r["fps"])
    T = int(round(n_src / fps * FPS))
    if not (1 <= T <= T_FULL_MAX):
        raise SystemExit(f"{r['clip']}: full-clip length {T} outside 1..{T_FULL_MAX}")
    return T


class FullClips:
    """Rebuilds full-clip frames [len(rows), 32, 96, 96] (zero-padded) + T for given cache rows."""

    def __init__(self, paths):
        d = cv_window_dir(paths)
        self.rows = np.load(d / "rows.npy")
        self.pos = {int(r): j for j, r in enumerate(self.rows)}
        self.T = np.load(d / "full_clip_T.npy")
        self.off = np.load(d / "extra_offsets.npy")
        self.k = np.load(d / "extra_k.npy")
        self.extra = np.load(d / "extra_frames.npy", mmap_mode="r")
        self.cache = np.load(paths["cache_root"] / "frames.npy", mmap_mode="r")
        with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as f:
            self.k0 = np.array([int(r["k0"]) for r in csv.DictReader(f)], np.int64)
        self.info = __import__("json").load(open(d / "info.json", encoding="utf-8"))

    def get(self, rows):
        rows = np.asarray(rows, np.int64)
        out = np.zeros((len(rows), T_FULL_MAX, 96, 96), np.uint8)
        T = np.zeros(len(rows), np.int64)
        for i, r in enumerate(rows):
            j = self.pos[int(r)]  # KeyError = a row outside train+val (e.g. test): never served
            t, k0 = int(self.T[j]), int(self.k0[r])
            T[i] = t
            k = np.arange(t)
            inw = (k >= k0) & (k < k0 + T_WIN)
            if inw.any():
                out[i, k[inw]] = self.cache[r, k[inw] - k0]
            a, b = self.off[j], self.off[j + 1]
            if b > a:
                out[i, self.k[a:b]] = self.extra[a:b]
            if int((~inw).sum()) != b - a:
                raise SystemExit(f"cache row {r}: {int((~inw).sum())} frames outside the window, {b - a} stored")
        return out, T


def main():
    paths = load_paths()
    out = cv_window_dir(paths); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["official_split"] in ("train", "val")]
    proc = paths["processed_root"]
    N = len(rows)
    vrows = np.array([int(r["i"]) for r in rows], np.int64)
    Ts, offs, ks, frames, n_pad = np.zeros(N, np.int64), [0], [], [], 0
    direct = {}
    for j, r in enumerate(rows):
        word, stem = r["clip"].split("/")
        crops = np.load(proc / r["official_split"] / word / f"{stem}.npz")["data"]
        n_src, fps = len(crops), float(r["fps"])
        if n_src != int(r["n_src_frames"]):
            raise SystemExit(f"{r['clip']}: {n_src} frames in processed npz but {r['n_src_frames']} in index.csv")
        T = full_clip_k(r)
        k = np.arange(T)
        s, valid = src_of(k, fps, n_src)
        n_pad += int((~valid).sum())  # edge frame repeated, same rule as build_eval_windows
        k0 = int(r["k0"])
        outside = (k < k0) | (k >= k0 + T_WIN)
        Ts[j] = T
        ks.append(k[outside].astype(np.int16)); frames.append(crops[s[outside]])
        offs.append(offs[-1] + int(outside.sum()))
        if j < 200:
            direct[int(r["i"])] = crops[s]
        if j % 2000 == 0:
            print(f"{j}/{N} clips, {time.time() - t0:.0f} s", flush=True)
    np.save(out / "rows.npy", vrows)
    np.save(out / "full_clip_T.npy", Ts)
    np.save(out / "extra_offsets.npy", np.array(offs, np.int64))
    np.save(out / "extra_k.npy", np.concatenate(ks))
    np.save(out / "extra_frames.npy", np.concatenate(frames).astype(np.uint8))
    save_json(dict(part=PART, n=N, n_train=sum(r["official_split"] == "train" for r in rows),
                   n_val=sum(r["official_split"] == "val" for r in rows), extra_frames=int(offs[-1]), full_clip_padded_frames=n_pad,
                   full_clip_T_counts={int(t): int((Ts == t).sum()) for t in np.unique(Ts)},
                   seconds=round(time.time() - t0, 1)), out / "info.json")
    # checks: (1) direct build for the first 200 rows, (2) the official val full clips from build_eval_windows
    fc = FullClips(paths)
    r200 = np.array(list(direct))
    got, T = fc.get(r200)
    for i, r in enumerate(r200):
        if not np.array_equal(got[i, :T[i]], direct[int(r)]) or got[i, T[i]:].any():
            raise SystemExit(f"STOP: rebuilt full clip of cache row {r} differs from the direct build")
    ev = eval_cache_dir(paths)
    vr = np.load(ev / "val_rows.npy")
    ref, refT = np.load(ev / "full_clip_frames.npy", mmap_mode="r"), np.load(ev / "full_clip_T.npy")
    for s0 in range(0, len(vr), 256):
        g, gT = fc.get(vr[s0:s0 + 256])
        if not (np.array_equal(gT, refT[s0:s0 + 256]) and np.array_equal(g, ref[s0:s0 + 256])):
            raise SystemExit(f"STOP: rebuilt official-val full clips differ from cache_eval/full_clip_frames.npy "
                             f"(rows {s0}..{s0 + 256})")
    info = fc.info
    info.update(check_direct_rows=len(r200), check_official_val_rows_equal_build_eval_windows=int(len(vr)))
    save_json(info, out / "info.json")
    print(info)


if __name__ == "__main__":
    main()
