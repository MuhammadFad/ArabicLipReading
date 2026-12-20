"""Daou et al. VO on the official split. scripts/E_Baseline.sh trains/resumes, then reports.

    python -X utf8 -m src.e_baseline --check
    python -X utf8 -m src.e_baseline --resume

Use this entry point for VO. src.train.build_model builds DC-TCN, and its loader expects fixed lengths.
Keep the shared trainer unchanged so an E1 run can still resume.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.common import PROJECT_ROOT, env_info, load_config, load_labels, load_paths, save_json, set_seed
from src.data.dataset import LRWARDataset, load_index, make_loader, mixup_batch, split_indices
from src.evaluate import compute_metrics, predict, write_outputs
from src.losses import ce
from src.models.e_baseline import DaouVO
from src.train import _rng_state, _save, _set_rng, build_optimizer, build_scheduler, run_id_for

COUNTS = dict(train=14949, val=1873, test=1861)


def check_config(c):
    expected = dict(name="E_Baseline", architecture="daou_vo_mstcn", seed=1, batch_size=32, grad_accum=1,
                    optimizer="adamw", lr=0.0003, weight_decay=0.01, warmup_epochs=0, min_lr_ratio=0.,
                    label_smoothing=0., mixup_alpha=0.4, dropout=0.2, grad_clip=0., boundary_aug=None,
                    init="random", modality="video", use_boundary=False, distill=None,
                    split="official", num_classes=100, epochs=30, select="best", eval_every=1, eval_sets=["val"])
    for k, v in expected.items():
        if c[k] != v:
            raise SystemExit(f"STOP: E_Baseline needs {k}={v}, got {c[k]}")
    if (not c["aug"].get("variable_length") or c["aug"]["time_mask_max"] or c["aug"]["flip"] != 0.5
            or c["aug"].get("time_shift_max") or c["cache_ram"] or c["persistent_workers"]):
        raise SystemExit("STOP: expected variable-length VO training with the local cache")
    if (c.get("subset_frac", 1) != 1 or c.get("runs_subdir") or c.get("delete_last_when_done")
            or c.get("delete_checkpoints_when_done")):
        raise SystemExit("STOP: full E_Baseline uses all train rows and keeps both checkpoints under runs/")


def check_cache(paths):
    cache = paths["cache_root"]
    names = load_labels(paths)
    with open(paths["splits_root"] / "split_official.csv", encoding="utf-8-sig") as f:
        kept = {r["clip"]: (r["word"], r["split"]) for r in csv.DictReader(f) if r["kept_by_official_loader"] == "1"}
    with open(cache / "index.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["official_split"] for r in rows)
    if counts != COUNTS or len(names) != 100 or len(set(names)) != 100 or len(rows) != len(kept):
        raise SystemExit(f"STOP: check the cache and class list: {dict(counts)}, {len(names)} labels")
    for i, r in enumerate(rows):
        label = int(r["label"])
        if (int(r["i"]) != i or not 0 <= label < 100 or names[label] != r["word"]
                or kept.pop(r["clip"], None) != (r["word"], r["official_split"])):
            raise SystemExit(f"STOP: cache row {i} disagrees with the official split or class order")
        if r["official_split"] == "train":
            duration = float(r["end"]) - float(r["start"])
            if not math.isfinite(duration) or duration <= 0:
                raise SystemExit(f"STOP: invalid duration at cache row {i}")
    # The shared dataset reads boundary.npy even though E_Baseline doesn't pass boundaries to the model.
    for file, shape in [("frames.npy", (len(rows), 29, 96, 96)), ("boundary.npy", (len(rows), 29))]:
        a = np.load(cache / file, mmap_mode="r")
        if a.shape != shape or a.dtype != np.uint8:
            raise SystemExit(f"STOP: {file} expected uint8 {shape}, got {a.dtype} {a.shape}")
    print(f"official: {dict(counts)}, {len(names)} words.")


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def prepare(paths, cfg, d):
    # Don't silently reuse a different cache order, configuration or model implementation after a reconnect.
    cache = paths["cache_root"]
    # Teammates can push reports and other experiments without changing E_Baseline.
    h = hashlib.sha256()
    for name in ["train", "evaluate", "common", "losses", "models/e_baseline", "data/dataset", "e_baseline"]:
        h.update((PROJECT_ROOT / "src" / (name + ".py")).read_text(encoding="utf-8").encode())
    rev = dict(project=revision(PROJECT_ROOT), reference="crns-smartvision/lrwar@bc60f01652b329a9ae4a43d9f13ac2b0628f154d",
               train_sha256=h.hexdigest(),
               index_sha256=hashlib.sha256((cache / "index.csv").read_bytes()).hexdigest())
    d.mkdir(parents=True, exist_ok=True)
    info = d / "revisions.json"
    if info.exists():
        old = json.loads(info.read_text(encoding="utf-8"))
        if old["index_sha256"] != rev["index_sha256"]:
            raise SystemExit(f"STOP: cache index changed. Check {info} before resuming.")
        if old["train_sha256"] != rev["train_sha256"]:
            raise SystemExit(f"STOP: training code changed. Resume with project commit {old['project']}.")
        if old["project"] != rev["project"]:
            print(f"Project changed since start: {old['project']} -> {rev['project']}")
    elif any(d.iterdir()):
        raise SystemExit(f"STOP: run files without revisions.json in {d}. Check Drive sync.")
    meta = d / "config.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["config"] != cfg:
        raise SystemExit(f"STOP: full E_Baseline settings changed since {meta}. Restore the previous config.")
    log = d / "train_log.csv"
    epochs = []
    if log.exists():
        with open(log, newline="") as f:
            epochs = [int(r["epoch"]) for r in csv.DictReader(f)]
    if (d / "last.pt").exists():
        if not meta.exists() or not (d / "best.pt").exists():
            raise SystemExit(f"STOP: incomplete checkpoint files in {d}. Check Drive sync.")
        # Drive can sync train_log.csv ahead of last.pt. Never append duplicate epochs.
        last = torch.load(d / "last.pt", map_location="meta", weights_only=False)
        best = torch.load(d / "best.pt", map_location="meta", weights_only=True)
        if (last["run_id"] != d.name or best["run_id"] != d.name or best["epoch"] != last["best_epoch"]
                or epochs != list(range(1, last["epoch"] + 1)) or last["epoch"] > cfg["epochs"]):
            raise SystemExit(f"STOP: checkpoint/log mismatch in {d}. Check Drive sync before resuming.")
        print(f"resuming after epoch {last['epoch']}, best epoch {best['epoch']}")
    elif epochs or (d / "best.pt").exists():
        raise SystemExit(f"STOP: missing last.pt in {d}. Check Drive sync before restarting.")
    if not info.exists():
        save_json(rev, info)


# ----------------------------------------------------------------------------- training data
def variable_crop(frames, duration):
    # Daou et al., src/datasets/lrwar.py. The cache is already centred at 25 fps.
    n = len(frames)
    mid, half = (n - 1) // 2, int(duration * 25 / 2)
    left = random.randint(0, max(0, mid - half - 1))
    right = random.randint(min(n, mid + half + 1), n)
    return frames[left:right]


class TrainClips(LRWARDataset):
    def __init__(self, paths, indices, labels, aug):
        super().__init__(paths, indices, labels, train=True, aug=aug)
        rows = load_index(paths)
        self.durations = [float(rows[i]["end"]) - float(rows[i]["start"]) for i in indices]

    def __getitem__(self, j):
        x = variable_crop(self.raw(j), self.durations[j])
        return torch.from_numpy(self._video(x)), int(self.labels[j])


def collate_clips(batch):
    clips, labels = zip(*sorted(batch, key=lambda item: len(item[0]), reverse=True))
    lengths = torch.tensor([len(x) for x in clips])
    return pad_sequence(clips, batch_first=True), torch.tensor(labels), lengths


def build_model(cfg):
    m = DaouVO(cfg["num_classes"], cfg["dropout"])
    if cfg["channels_last"]:
        m.visual_frontend.resnet_trunk.to(memory_format=torch.channels_last)
    return m


def check_model(cfg, paths, device):
    split, labels, _, _ = split_indices(paths)
    ids = split["train"][:2]
    train = TrainClips(paths, ids, labels, cfg["aug"])
    x, y, lengths = collate_clips([train[0], train[1]])
    model = build_model(cfg).to(device)
    # Exercise both length-aware training and the fixed-length validation path on train clips only.
    with torch.autocast(device.type, enabled=cfg["amp"], dtype=torch.float16):
        z = model(x.to(device), lengths=lengths.to(device))
    loss = ce(z, y.to(device))
    loss.backward()
    if not torch.isfinite(loss) or not torch.isfinite(model.tcn_output.weight.grad).all():
        raise SystemExit("STOP: non-finite loss or gradient in VO check")
    model.eval()
    with torch.no_grad():
        x = LRWARDataset(paths, ids, labels)[0][0].unsqueeze(0).to(device)
        out = model(x)
    if out.shape != (1, 100) or not torch.isfinite(out).all():
        raise SystemExit("STOP: check VO output")
    print("3D conv + ResNet-18 + MS-TCN (VO), random init, no boundary channel")
    print(f"{sum(p.numel() for p in model.parameters()):,} params, {tuple(x.shape)} -> {tuple(out.shape)}")
    print(f"Backward OK, lengths {lengths.tolist()}. No weights saved.")
    print(f"{cfg['epochs']} epochs, bs {cfg['batch_size']}, AdamW {cfg['lr']:g}, cosine, no warmup")


# ----------------------------------------------------------------------------- one epoch
def train_epoch(model, dl, opt, sched, scaler, cfg, device):
    model.train()
    n = 0
    total_loss = total_correct = data_sec = 0.
    start = end = time.perf_counter()
    for x, y, lengths in dl:
        data_sec += time.perf_counter() - end
        x, y, lengths = (t.to(device, non_blocking=True) for t in (x, y, lengths))
        # The reference mixes the padded videos and pools using the first clip's length.
        x, (a, b), _, _, lam = mixup_batch(x, y, alpha=cfg["mixup_alpha"])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=cfg["amp"], dtype=torch.float16):
            z = model(x, lengths=lengths)
        loss = lam * ce(z, a) + (1 - lam) * ce(z, b)
        if not torch.isfinite(loss):
            raise SystemExit("STOP: non-finite VO training loss")
        scaler.scale(loss).backward()
        prev = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev:
            sched.step()
        pred = z.detach().argmax(1)
        total_correct += (lam * (pred == a).sum() + (1 - lam) * (pred == b).sum()).item()
        total_loss += loss.item() * len(y)
        n += len(y)
        end = time.perf_counter()
    return dict(train_loss=total_loss / n, train_top1=total_correct / n, data_sec=data_sec,
                compute_sec=end - start - data_sec, steps=len(dl))


def evaluate(model, dl, cfg, device):
    z, y, ids = predict(model, dl, device=device, amp=cfg["amp"])
    if not np.isfinite(z).all():
        raise SystemExit("STOP: non-finite evaluation logits")
    return z, y, ids


def score_best(d, model, dl, names, cfg, device, split="val"):
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    if ck["run_id"] != d.name:
        raise SystemExit("STOP: wrong best.pt")
    model.load_state_dict(ck["model"])
    z, y, ids = evaluate(model, dl, cfg, device)
    m, extra = compute_metrics(z, y, names)
    m.update(run_id=d.name, eval_set=split, ckpt="best.pt", ckpt_epoch=ck["epoch"], split_type=cfg["split"])
    write_outputs(d / f"eval_{split}_best", m, extra, names, z, y, ids)
    print(f"[{d.name}] {split} (best.pt, epoch {ck['epoch']}): top1 {m['top1']:.4f} "
          f"top5 {m['top5']:.4f} macroF1 {m['macro_f1']:.4f} (n={m['n']})")
    return {k: v for k, v in m.items() if k != "classification_report"}


# ----------------------------------------------------------------------------- full run
def train_run(cfg, paths, d, device):
    from torch.utils.tensorboard import SummaryWriter

    names = load_labels(paths)
    sp, labels, _, info = split_indices(paths, cfg["split"])
    tr, va = sp["train"], sp["val"]
    ds = TrainClips(paths, tr, labels, cfg["aug"])
    g = torch.Generator()
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, generator=g, collate_fn=collate_clips,
                    num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", drop_last=False)
    val = make_loader(LRWARDataset(paths, va, labels), cfg["eval_batch_size"], False, cfg["num_workers"],
                      seed=cfg["seed"], persistent_workers=False, pin_memory=device.type == "cuda")
    model = build_model(cfg).to(device)
    opt = build_optimizer(cfg, model)
    sched = build_scheduler(cfg, opt, len(dl))
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["amp"])
    meta = dict(run_id=d.name, config=cfg, seed=cfg["seed"], env=env_info(), command=sys.argv,
                paths_file=str(paths["_file"]), steps_per_epoch=len(dl),
                model=dict(loaded_from=None, params=sum(p.numel() for p in model.parameters())),
                data=dict(info, n_train=len(tr), n_val=len(va), eval_sets=dict(val=len(va)), smoke_n=None,
                          subset_frac=1., cache_info=str(paths["cache_root"] / "cache_info.json")),
                created=time.strftime("%Y-%m-%d %H:%M:%S"), resumed=[])
    first, best, best_ep = 0, -1., -1
    log = d / "train_log.csv"
    if (d / "last.pt").exists():
        ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        first, best, best_ep = ck["epoch"], ck["best_val_top1"], ck["best_epoch"]
        _set_rng(ck["rng"])
        del ck
        old = json.loads((d / "config.json").read_text(encoding="utf-8"))
        meta["created"], meta["resumed"] = old["created"], old["resumed"] + [meta["created"]]
    save_json(meta, d / "config.json")
    np.savez_compressed(d / "data_indices.npz", train=tr, val=va, eval_val=va)
    fields = ("epoch lr train_loss train_top1 val_loss val_top1 val_top5 epoch_sec data_sec "
              "compute_sec eval_sec peak_mem_gb steps").split()
    if first == 0:
        with open(log, "w", newline="") as f:
            csv.writer(f).writerow(fields)
    print(f"{d.name}: {len(tr)} train / {len(va)} val, {len(dl)} steps/epoch, epochs {first}->{cfg['epochs']}")
    with SummaryWriter(str(d / "tb")) as tb:
        for ep in range(first + 1, cfg["epochs"] + 1):
            g.manual_seed(cfg["seed"] + ep - 1)  # reproducible shuffle and worker seeds on resume
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            lr = opt.param_groups[0]["lr"]
            t0 = time.perf_counter()
            row = train_epoch(model, dl, opt, sched, scaler, cfg, device)
            t1 = time.perf_counter()
            z, y, _ = evaluate(model, val, cfg, device)
            loss = ce(torch.from_numpy(z), torch.from_numpy(y)).item()
            m, _ = compute_metrics(z, y, names, full=False)
            t2 = time.perf_counter()
            peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.
            row.update(epoch=ep, lr=lr, val_loss=loss, val_top1=m["top1"], val_top5=m["top5"],
                       epoch_sec=t2 - t0, eval_sec=t2 - t1, peak_mem_gb=peak)
            state = dict(model=model.state_dict(), epoch=ep, run_id=d.name)
            if m["top1"] > best:
                best, best_ep = m["top1"], ep
                _save(dict(state, val_top1=best), d / "best.pt")
            _save(dict(state, optimizer=opt.state_dict(), scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                       best_val_top1=best, best_epoch=best_ep, rng=_rng_state()), d / "last.pt")
            with open(log, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            for key in fields[1:8]:
                tb.add_scalar(key, row[key], ep)
            tb.flush()
            print(f"[{d.name}] epoch {ep}/{cfg['epochs']} train loss {row['train_loss']:.4f} "
                  f"top1 {row['train_top1']:.4f} | val loss {loss:.4f} top1 {m['top1']:.4f} "
                  f"top5 {m['top5']:.4f}{' *' if best_ep == ep else ''} | {t2 - t0:.1f}s peak {peak:.2f} GB")
    result = score_best(d, model, val, names, cfg, device)
    save_json(dict(run_id=d.name, best_val_top1=best, best_epoch=best_ep, selected="best.pt",
                   results=dict(val=result)), d / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/E_Baseline.yaml")
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true", help="train or resume the full study")
    action.add_argument("--final-test", action="store_true", help="separate held-out evaluation after model selection")
    a = ap.parse_args()
    cfg, paths = load_config(a.config), load_paths()
    check_config(cfg)
    check_cache(paths)
    if not torch.cuda.is_available():
        raise SystemExit("STOP: select a GPU runtime")
    device = torch.device("cuda")
    set_seed(cfg["seed"], cfg["deterministic"], cfg["cudnn_benchmark"])
    d = paths["runs_root"] / run_id_for(cfg, "full")
    if a.check:
        check_model(cfg, paths, device)
        print("run ->", d)
        return
    if a.final_test and not (d / "summary.json").is_file():
        raise SystemExit("STOP: finish the full run first")
    prepare(paths, cfg, d)
    if a.final_test:
        from src.e_baseline_report import collect
        collect(d)
        sp, labels, _, _ = split_indices(paths)
        ds = LRWARDataset(paths, sp["test"], labels)
        dl = make_loader(ds, cfg["eval_batch_size"], False, cfg["num_workers"])
        score_best(d, build_model(cfg).to(device), dl, load_labels(paths), cfg, device, "test")
    elif (d / "summary.json").exists():
        print(f"{d.name}: summary.json present, skipping training")
    else:
        train_run(cfg, paths, d, device)


if __name__ == "__main__":
    main()
