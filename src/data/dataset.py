"""LRW-AR dataset over the fixed-window cache (src/data/build_cache.py).

Video: uint8 [29,96,96] -> float [29,88,88]; train: random 88x88 crop (same for all frames), horizontal flip
(p=0.5), normalise ((x/255-0.421)/0.165, the LRW statistics the released models were trained with) and one
time mask of up to 0.6 s (15 frames) filled with the clip mean (Ma et al. defaults); eval: centre crop.
Audio: int16 [18560] -> float, train: babble noise at a random SNR in {-5..20 dB, clean} (Ma et al.), then
per-utterance normalisation; eval: normalisation only.
Mixup is applied per batch on the GPU (`mixup_batch`), so it also mixes boundaries / teacher targets.

--cache_ram: the needed rows are copied once into a *named shared-memory block*; DataLoader workers attach to
it by name, so there is one copy in RAM even with Windows' spawn-based workers.
"""
import csv
import random
from multiprocessing import shared_memory

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

MEAN, STD = 0.421, 0.165
CROP = 88


# ----------------------------------------------------------------------------- index / splits
def load_index(paths):
    rows = list(csv.DictReader(open(paths["cache_root"] / "index.csv", encoding="utf-8-sig")))
    for r in rows:
        r["i"] = int(r["i"]); r["label"] = int(r["label"]); r["has_audio"] = int(r["has_audio"])
    return rows


def split_indices(paths, split="official", modality="video", log=None):
    """-> dict train/val/test of cache row indices (+ 'speaker' cluster ids per row).
    split='official' uses the dataset's folders; split='speaker' uses splits/split_speaker_independent.csv."""
    rows = load_index(paths)
    info = {}
    if split == "official":
        assign = {r["clip"]: r["official_split"] for r in rows}
    elif split == "speaker":
        sp = list(csv.DictReader(open(paths["splits_root"] / "split_speaker_independent.csv", encoding="utf-8-sig")))
        assign = {r["clip"]: r["split"] for r in sp}
    else:
        raise ValueError(split)
    speaker = np.full(len(rows), -1, np.int64)
    sp_file = paths["splits_root"] / "split_speaker_independent.csv"
    if sp_file.exists():
        cl = {r["clip"]: int(r["speaker_cluster"]) for r in csv.DictReader(open(sp_file, encoding="utf-8-sig"))}
        speaker = np.array([cl.get(r["clip"], -1) for r in rows])
    out = {"train": [], "val": [], "test": []}
    no_audio = 0
    for r in rows:
        if modality == "audio" and not r["has_audio"]:
            no_audio += 1
            continue
        out[assign[r["clip"]]].append(r["i"])
    out = {k: np.array(v, np.int64) for k, v in out.items()}
    info.update(split=split, modality=modality, counts={k: int(len(v)) for k, v in out.items()},
                excluded_no_audio=no_audio)
    if log:
        log(f"split={split} modality={modality} counts={info['counts']} excluded_no_audio={no_audio}")
    labels = np.array([r["label"] for r in rows])
    return out, labels, speaker, info


def stratified_subset(idx, labels, frac, seed=0):
    """Per-word stratified subsample of the cache rows `idx` (training rows only - the caller passes them).
    Every word gets the same number k = max(1, round(frac * len(idx) / n_words)) of clips (all of a word's clips
    if it has fewer than k). Deterministic for a given seed; returns a sorted array of cache row ids."""
    idx = np.asarray(idx, np.int64)
    if frac >= 1.0:
        return np.sort(idx)
    words = np.unique(labels[idx])
    k = max(1, int(round(frac * len(idx) / len(words))))
    rs = np.random.RandomState(seed)
    out = []
    for w in words:  # sorted word order -> deterministic
        cand = np.sort(idx[labels[idx] == w])
        out.append(rs.choice(cand, min(k, len(cand)), replace=False))
    return np.sort(np.concatenate(out))


# ----------------------------------------------------------------------------- shared RAM cache
class SharedArray:
    """numpy array in a named shared-memory block; picklable by name (workers attach, no copy)."""

    def __init__(self, arr=None, name=None, shape=None, dtype=None):
        if arr is not None:
            self.shm = shared_memory.SharedMemory(create=True, size=max(1, arr.nbytes))
            self.shape, self.dtype, self.owner = arr.shape, arr.dtype, True
            np.ndarray(arr.shape, arr.dtype, buffer=self.shm.buf)[:] = arr
        else:
            self.shm = shared_memory.SharedMemory(name=name)
            self.shape, self.dtype, self.owner = shape, dtype, False
        self.name = self.shm.name
        self.array = np.ndarray(self.shape, self.dtype, buffer=self.shm.buf)

    def __getstate__(self):
        return dict(name=self.name, shape=self.shape, dtype=self.dtype)

    def __setstate__(self, s):
        self.__init__(name=s["name"], shape=s["shape"], dtype=s["dtype"])

    def close(self):
        self.array = None
        self.shm.close()
        if self.owner:
            self.shm.unlink()


# ----------------------------------------------------------------------------- dataset
class LRWARDataset(Dataset):
    def __init__(self, paths, indices, labels, modality="video", train=False, use_boundary=False,
                 cache_ram=False, aug=None, eval_crop="center", boundary_aug=None):
        self.eval_crop = eval_crop  # eval only: "center" (88x88, default) | "full" (96x96, for TTA crops on the GPU)
        self.cache_root = str(paths["cache_root"])
        self.indices = np.asarray(indices, np.int64)
        self.labels = labels[self.indices]
        # boundary_aug (train only): {p, p_fixed, jitter_sec, span: [start, end]} - with prob p the clip's boundary is
        # rebuilt from an approximate span: the fixed mean train span (prob p_fixed) or the true span with start/end
        # each shifted by U(-jitter, +jitter) s. Same frame-centre rule as the cache (src/data/windowing.py).
        self.baug = boundary_aug if (train and boundary_aug and boundary_aug.get("p", 0) > 0) else None
        if self.baug:
            rows = load_index(paths)
            self.k0 = np.array([int(rows[i]["k0"]) for i in self.indices])
            self.times = np.array([(float(rows[i]["start"]), float(rows[i]["end"])) for i in self.indices])
        self.modality, self.train, self.use_boundary = modality, train, use_boundary
        self.aug = dict(time_mask_max=15, flip=0.5, noise=True, time_shift_max=0) | (aug or {})
        self.boundary = np.load(paths["cache_root"] / "boundary.npy")[self.indices].astype(np.float32)
        self.ram = None
        self._mm = None
        self.noise = None
        if modality == "audio" and train and self.aug["noise"]:
            nf = paths["third_party_tcn"] / "data" / "babbleNoise_resample_16K.npy"
            self.noise = np.load(nf).astype(np.float32)
        if cache_ram:
            mm = self._memmap()
            order = np.argsort(self.indices)  # sorted reads are much faster from a memmap
            buf = np.empty((len(self.indices),) + mm.shape[1:], mm.dtype)
            buf[order] = mm[self.indices[order]]
            self.ram = SharedArray(buf)
            del buf
            self._mm = None

    def _memmap(self):
        if self._mm is None:
            name = "frames.npy" if self.modality == "video" else "audio.npy"
            self._mm = np.load(f"{self.cache_root}/{name}", mmap_mode="r")
        return self._mm

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_mm"] = None  # re-open the memmap in each worker
        return s

    def __len__(self):
        return len(self.indices)

    def raw(self, j):
        return self.ram.array[j] if self.ram is not None else self._memmap()[self.indices[j]]

    def _video(self, x):
        x = x.astype(np.float32) / 255.0
        if self.train:
            dy, dx = np.random.randint(0, 96 - CROP + 1, size=2)
            x = x[:, dy:dy + CROP, dx:dx + CROP]
            if np.random.rand() < self.aug["flip"]:
                x = x[:, :, ::-1]
        elif self.eval_crop == "center":
            o = (96 - CROP) // 2
            x = x[:, o:o + CROP, o:o + CROP]
        x = (x - MEAN) / STD
        if self.train and self.aug["time_mask_max"] > 0:
            L = np.random.randint(0, self.aug["time_mask_max"])
            if L > 0:
                t0 = random.randrange(0, len(x) - L)
                x = x.copy()
                x[t0:t0 + L] = x.mean()
        return np.ascontiguousarray(x, dtype=np.float32)

    def _audio(self, x):
        x = x.astype(np.float32) / 32768.0
        if self.train and self.noise is not None:
            snr = random.choice([-5, 0, 5, 10, 15, 20, 9999])
            if snr != 9999:
                s0 = random.randint(0, len(self.noise) - len(x))
                n = self.noise[s0:s0 + len(x)]
                ps, pn = np.mean(x ** 2), np.mean(n ** 2)
                if ps > 0 and pn > 0:
                    x = x + n * np.sqrt(ps / pn / (10 ** (snr / 10)))
        sd = x.std()
        return ((x - x.mean()) / (sd if sd > 0 else 1.0)).astype(np.float32)

    def __getitem__(self, j):
        x = self.raw(j)
        x = self._video(x) if self.modality == "video" else self._audio(x)
        b = self.boundary[j]
        if self.baug is not None and random.random() < self.baug["p"]:
            if random.random() < self.baug.get("p_fixed", 0.5):
                s, e = self.baug["span"]
            else:
                jt = self.baug.get("jitter_sec", 0.1)
                s, e = self.times[j] + np.random.uniform(-jt, jt, 2)
                e = max(e, s + 0.04)  # keep at least one frame
            t_mid = (self.k0[j] + np.arange(len(b)) + 0.5) / 25.0
            b = ((t_mid >= s) & (t_mid < e)).astype(np.float32)
            if b.sum() == 0:
                b[np.argmin(np.abs(t_mid - 0.5 * (s + e)))] = 1.0
        m = int(self.aug.get("time_shift_max", 0))
        if self.train and self.modality == "video" and m > 0:
            # temporal shift (C28): output frame t shows window frame t - s, s ~ U{-m..m}; edge frames repeated.
            # The boundary moves with the frames, so it still marks the frames where the word is spoken.
            s = random.randint(-m, m)
            if s:
                idx = np.clip(np.arange(len(x)) - s, 0, len(x) - 1)
                x, b = np.ascontiguousarray(x[idx]), b[idx]
        return (torch.from_numpy(x), int(self.labels[j]), int(self.indices[j]),
                torch.from_numpy(np.ascontiguousarray(b, np.float32)))

    def close(self):
        if self.ram is not None:
            self.ram.close()
            self.ram = None


def _worker_init(worker_id):
    s = torch.initial_seed() % 2 ** 32  # distinct per worker and per epoch, derived from the run seed
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, train, num_workers=4, seed=0, pin_memory=True, persistent_workers=True,
                prefetch_factor=4):
    g = torch.Generator()
    g.manual_seed(seed)
    kw = dict(batch_size=batch_size, shuffle=train, drop_last=train, num_workers=num_workers,
              pin_memory=pin_memory, worker_init_fn=_worker_init, generator=g)
    if num_workers > 0:
        kw.update(persistent_workers=persistent_workers, prefetch_factor=prefetch_factor)
    return DataLoader(ds, **kw)


def mixup_batch(x, y, boundary=None, teacher=None, alpha=0.4, generator=None):
    """Mixup on the GPU. Returns mixed x / boundary, (y_a, y_b), (t_a, t_b), lam."""
    if alpha <= 0:
        return x, (y, y), boundary, (teacher, teacher), 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device, generator=generator)
    x = lam * x + (1 - lam) * x[perm]
    if boundary is not None:
        boundary = lam * boundary + (1 - lam) * boundary[perm]
    t = (teacher, teacher[perm]) if teacher is not None else (None, None)
    return x, (y, y[perm]), boundary, t, lam
