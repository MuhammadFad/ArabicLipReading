"""Full E1 checks. The notebook inspects the model; scripts/E1_full.sh uses --prepare before src.train.

    python -X utf8 -m src.e1_full_check
    python -X utf8 -m src.e1_full_check --prepare
"""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter

import numpy as np

from src.common import PROJECT_ROOT, load_config, load_labels, load_paths, save_json

COUNTS = dict(train=14949, val=1873, test=1861)


def check_config(c):
    expected = dict(name="E1_random", init="random", modality="video", use_boundary=False, distill=None,
                    split="official", num_classes=100, epochs=30, select="best", eval_every=1, eval_sets=["val"])
    for k, v in expected.items():
        if c[k] != v:
            raise SystemExit(f"STOP: E1 needs {k}={v}, got {c[k]}")
    if (c.get("subset_frac", 1) != 1 or c.get("runs_subdir") or c.get("delete_last_when_done")
            or c.get("delete_checkpoints_when_done")):
        raise SystemExit("STOP: full E1 uses all train rows and keeps both checkpoints under runs/")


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
    # The shared dataset reads boundary.npy even though E1 doesn't pass boundaries to the model.
    for file, shape in [("frames.npy", (len(rows), 29, 96, 96)), ("boundary.npy", (len(rows), 29))]:
        a = np.load(cache / file, mmap_mode="r")
        if a.shape != shape or a.dtype != np.uint8:
            raise SystemExit(f"STOP: {file} expected uint8 {shape}, got {a.dtype} {a.shape}")
    print(f"official: {dict(counts)}, {len(names)} words. E1 evaluates val only.")
    return next(i for i, r in enumerate(rows) if r["official_split"] == "train")


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def prepare(paths, cfg, d):
    # Don't silently reuse a different cache order, configuration or model implementation after a reconnect.
    cache = paths["cache_root"]
    # Teammates can push reports and other experiments without changing E1.
    h = hashlib.sha256()
    for name in ["train", "evaluate", "common", "losses", "models/visual", "data/dataset"]:
        # LF-normalised: a Windows checkout (core.autocrlf) has CRLF bytes for the same committed code as Colab
        h.update((PROJECT_ROOT / "src" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n"))
    rev = dict(project=revision(PROJECT_ROOT), tcn=revision(paths["third_party_tcn"]), train_sha256=h.hexdigest(),
               index_sha256=hashlib.sha256((cache / "index.csv").read_bytes()).hexdigest())
    d.mkdir(parents=True, exist_ok=True)
    info = d / "revisions.json"
    if info.exists():
        old = json.loads(info.read_text(encoding="utf-8"))
        if old["index_sha256"] != rev["index_sha256"] or old["tcn"] != rev["tcn"]:
            raise SystemExit(f"STOP: cache index or TCN revision changed. Check {info} before resuming.")
        if old["train_sha256"] != rev["train_sha256"]:
            raise SystemExit(f"STOP: training code changed. Resume with project commit {old['project']}.")
        if old["project"] != rev["project"]:
            print(f"Project changed since start: {old['project']} -> {rev['project']}")
    elif any(d.iterdir()):
        raise SystemExit(f"STOP: run files without revisions.json in {d}. Check Drive sync.")
    meta = d / "config.json"
    sep = lambda c: dict(c, _config_file=str(c.get("_config_file")).replace("\\", "/"))  # Windows vs Colab paths
    if meta.exists() and sep(json.loads(meta.read_text(encoding="utf-8"))["config"]) != sep(cfg):
        raise SystemExit(f"STOP: full E1 settings changed since {meta}. Restore the previous config.")
    log = d / "train_log.csv"
    epochs = []
    if log.exists():
        with open(log, newline="") as f:
            epochs = [int(r["epoch"]) for r in csv.DictReader(f)]
    if (d / "last.pt").exists():
        import torch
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


def main():
    import torch
    from src.data.dataset import LRWARDataset, split_indices
    from src.train import build_model, run_id_for

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/E1_full.yaml")
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    cfg, paths = load_config(a.config), load_paths()
    check_config(cfg)
    i = check_cache(paths)
    if not torch.cuda.is_available():
        raise SystemExit("STOP: select a GPU runtime")
    d = paths["runs_root"] / run_id_for(cfg, "full")
    if a.prepare:
        prepare(paths, cfg, d)
        return
    # One real training clip, centre crop, no weight update. src.train starts fresh in its own process.
    _, labels, _, _ = split_indices(paths, "official")
    ds = LRWARDataset(paths, [i], labels)
    x = ds[0][0].unsqueeze(0).cuda()
    model = build_model(cfg, paths).cuda().eval()
    with torch.no_grad():
        y = model(x)
    if model.loaded_from or tuple(y.shape) != (1, 100) or not torch.isfinite(y).all():
        raise SystemExit("STOP: check E1 init / output")
    print("3D conv + ResNet-18 + DC-TCN, random init, no boundary input")
    print(f"{sum(p.numel() for p in model.parameters()):,} params, {tuple(x.shape)} -> {tuple(y.shape)}")
    print(f"{cfg['epochs']} epochs, bs {cfg['batch_size']}, lr {cfg['lr']}, smoothing {cfg['label_smoothing']}")
    print("run ->", d)


if __name__ == "__main__":
    main()
