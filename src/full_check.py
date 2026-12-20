"""Checks for the full runs E2, E3_c4aug, E4, E5, E5b and E2_c28 (same pattern as src.e1_full_check / src.e3_full_check, whose
cache and resume checks are reused unchanged). The notebook runs the model check; scripts/full_run.sh uses --prepare.

    python -X utf8 -m src.full_check --exp E5 --seed 1
    python -X utf8 -m src.full_check --exp E5 --seed 1 --prepare
    python -X utf8 -m src.full_check --exp E5 --seed 1 --run_id     # print the run id only
"""
import argparse
import hashlib
import json

import numpy as np

from src.common import load_config, load_paths, save_json
from src.e1_full_check import check_cache, prepare

VISUAL = dict(modality="video", lr=6e-4, label_smoothing=0.1, dropout=0.2, weight_decay=0.01, mixup_alpha=0.4,
              batch_size=32)
BAUG = {"p": 0.5, "p_fixed": 0.5, "jitter_sec": 0.1, "span": [0.3286934948826008, 0.7768956179008629]}
EXPS = {
    "E2": dict(config="configs/E2_full.yaml", tag="full", time_shift=0,
               expect=dict(name="E2_lrw_video", init="lrw_video", use_boundary=False, distill=None, boundary_aug=None,
                           **VISUAL)),
    "E3_c4aug": dict(config="configs/E3_c4aug_full.yaml", tag="full_c4aug", time_shift=3,
                     expect=dict(name="E3_lrw_boundary", init="lrw_boundary", use_boundary=True, distill=None,
                                 boundary_aug=BAUG, **VISUAL)),
    "E4": dict(config="configs/E4_full.yaml", tag="full", time_shift=0,
               expect=dict(name="E4_audio_teacher", modality="audio", init="lrw_audio_boundary", use_boundary=True,
                           distill=None, boundary_aug=None, lr=3e-4, batch_size=64, mixup_alpha=0.4, label_smoothing=0.0)),
    "E5": dict(config="configs/E5_full.yaml", tag="full", time_shift=0,
               expect=dict(name="E5_lrw_boundary_kd", init="lrw_boundary", use_boundary=True, boundary_aug=None,
                           **VISUAL)),
    "E5b": dict(config="configs/E5b_c4_kd_full.yaml", tag="full", time_shift=3, guard=True,
                expect=dict(name="E5b_c4_kd", init="lrw_boundary", use_boundary=True, boundary_aug=BAUG, **VISUAL)),
    "E2_c28": dict(config="configs/E2_c28_full.yaml", tag="full", time_shift=3, guard=True,
                   expect=dict(name="E2_c28", init="lrw_video", use_boundary=False, distill=None, boundary_aug=None,
                               **VISUAL)),
}
KD_EXPS = ("E5", "E5b")
SPAN_EXPS = ("E3_c4aug", "E5b")
TEACHER_SHA_PREFIX = "e579684f5123"  # the full E4 teacher's teacher_logits.npy (verified 2026-12-21, C32)
COMMON = dict(split="official", num_classes=100, epochs=30, select="best", eval_every=1, eval_sets=["val"])
KD = dict(alpha=0.5, T=4.0, teacher_seed=1)


def load(exp, seed):
    return load_config(EXPS[exp]["config"], {"seed": seed, "split": "official", "eval_sets": ["val"]})


def run_id(exp, seed):
    from src.train import run_id_for
    return run_id_for(load(exp, seed), EXPS[exp]["tag"])


def check_config(exp, c):
    for k, v in {**COMMON, **EXPS[exp]["expect"]}.items():
        if c.get(k) != v:
            raise SystemExit(f"STOP: full {exp} needs {k}={v}, got {c.get(k)}")
    if int(c.get("aug", {}).get("time_shift_max", 0)) != EXPS[exp]["time_shift"]:
        raise SystemExit(f"STOP: full {exp} needs aug.time_shift_max={EXPS[exp]['time_shift']}")
    if exp in SPAN_EXPS:  # the written-out span must be the mean official-TRAIN word span (never val/test)
        import csv  # plain csv, no torch import (the report imports this after matplotlib)
        with open(load_paths()["cache_root"] / "index.csv", encoding="utf-8-sig") as fh:
            tr = [r for r in csv.DictReader(fh) if r["official_split"] == "train"]
        span = [float(np.mean([float(r["start"]) for r in tr])), float(np.mean([float(r["end"]) for r in tr]))]
        if not np.allclose(span, c["boundary_aug"]["span"], rtol=0, atol=1e-9):
            raise SystemExit(f"STOP: boundary_aug.span {c['boundary_aug']['span']} != train mean span {span}")
    if exp in KD_EXPS:
        d = c.get("distill") or {}
        if any(d.get(k) != v for k, v in KD.items()) or "_full/" not in str(d.get("teacher_logits")):
            raise SystemExit(f"STOP: full {exp} needs distill {KD} and the full E4 teacher, got {d}")
    if (c.get("subset_frac", 1) != 1 or c.get("runs_subdir") or c.get("delete_last_when_done")
            or c.get("delete_checkpoints_when_done")):
        raise SystemExit(f"STOP: full {exp} uses all train rows and keeps both checkpoints under runs/")


def check_audio(paths, n):
    a = np.load(paths["cache_root"] / "audio.npy", mmap_mode="r")
    if a.shape[0] != n or a.ndim != 2:
        raise SystemExit(f"STOP: audio.npy expected ({n}, samples), got {a.shape}. Copy cache/audio.npy to Drive.")
    print(f"audio.npy {a.dtype} {a.shape}")


def check_teacher(paths, cfg):
    """E5: the teacher file must hold logits for exactly the official TRAIN rows (NaN for val/test: no leakage)."""
    import csv
    from src.train import teacher_path
    f = teacher_path(cfg, paths)
    if not f.is_file():
        raise SystemExit(f"STOP: {f} missing. Run the full E4 teacher first (colab/E4_full_colab.ipynb).")
    t = np.load(f, mmap_mode="r")
    with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as fh:
        split = np.array([r["official_split"] for r in csv.DictReader(fh)])
    have = np.isfinite(t).all(1)
    if t.shape != (len(split), 100) or not np.array_equal(have, split == "train"):
        raise SystemExit(f"STOP: {f}: shape {t.shape}, {int(have.sum())} rows with targets, "
                         f"{int((have & (split != 'train')).sum())} on val/test. Expected exactly the train rows.")
    info = json.loads((f.parent / "teacher_logits_info.json").read_text(encoding="utf-8"))
    if info.get("crossfit") or info.get("teacher_run") != f.parent.name:
        raise SystemExit(f"STOP: unexpected teacher info in {f.parent}: {info}")
    sha = hashlib.sha256(open(f, "rb").read()).hexdigest()
    if not sha.startswith(TEACHER_SHA_PREFIX):
        raise SystemExit(f"STOP: teacher_logits.npy sha256 {sha[:12]}... does not start with {TEACHER_SHA_PREFIX} "
                         "(the verified full E4 teacher). Not training.")
    print(f"teacher {info['teacher_run']} (epoch {info['teacher_epoch']}): val top-1 {info['teacher_val_top1']:.4f}, "
          f"top-1 on its own train clips {info['teacher_train_top1']:.4f}; {int(have.sum())} train rows")
    return dict(file=str(f), sha256=sha, teacher_run=info["teacher_run"], teacher_epoch=info["teacher_epoch"])


def main():
    import torch
    from src.data.dataset import LRWARDataset, split_indices
    from src.train import build_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run_id", action="store_true")
    a = ap.parse_args()
    if a.run_id:
        print(run_id(a.exp, a.seed)); return
    cfg, paths = load(a.exp, a.seed), load_paths()
    check_config(a.exp, cfg)
    i = check_cache(paths)
    if a.exp == "E4":
        import csv
        with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as fh:
            check_audio(paths, sum(1 for _ in csv.DictReader(fh)))
    teacher = check_teacher(paths, cfg) if a.exp in KD_EXPS else None
    if not torch.cuda.is_available():
        raise SystemExit("STOP: select a GPU runtime")
    d = paths["runs_root"] / run_id(a.exp, a.seed)
    if a.prepare:
        saved = cfg
        if teacher:  # src.train records the resolved teacher path in the saved config (train.py, distill block)
            from src.train import teacher_path
            saved = dict(cfg, distill=dict(cfg["distill"], resolved_teacher_logits=str(teacher_path(cfg, paths)),
                                           dummy=False))
        prepare(paths, saved, d)  # cache/TCN/training-code revisions, Drive-sync and log/checkpoint consistency
        if teacher:  # a resumed E5 must keep the teacher it started with
            tf = d / "teacher_revision.json"
            if tf.exists() and json.loads(tf.read_text(encoding="utf-8"))["sha256"] != teacher["sha256"]:
                raise SystemExit(f"STOP: teacher_logits.npy changed since {d.name} started. Check {tf}.")
            if not tf.exists():
                save_json(teacher, tf)
        return
    # One real training clip (eval transform), no weight update.
    _, labels, _, _ = split_indices(paths, "official", cfg["modality"])
    ds = LRWARDataset(paths, [i], labels, cfg["modality"], False, cfg["use_boundary"], False)
    x, _, _, b = ds[0]
    model = build_model(cfg, paths).cuda().eval()
    with torch.no_grad():
        y = model(x.unsqueeze(0).cuda(), b.unsqueeze(0).cuda() if cfg["use_boundary"] else None)
    if not model.loaded_from or tuple(y.shape) != (1, 100) or not torch.isfinite(y).all():
        raise SystemExit(f"STOP: check {a.exp} init / output (loaded_from={model.loaded_from}, out {tuple(y.shape)})")
    print(f"{a.exp}: {cfg['modality']} model, init from {model.loaded_from}, boundary input {cfg['use_boundary']}")
    print(f"{sum(p.numel() for p in model.parameters()):,} params, {tuple(x.shape)} -> {tuple(y.shape)}")
    print(f"seed {cfg['seed']}, {cfg['epochs']} epochs, bs {cfg['batch_size']}, lr {cfg['lr']}, smoothing "
          f"{cfg['label_smoothing']}, mixup {cfg['mixup_alpha']}, dropout {cfg['dropout']}, "
          f"boundary_aug {cfg.get('boundary_aug')}, time_shift {cfg.get('aug', {}).get('time_shift_max', 0)}, "
          f"distill {cfg.get('distill')}")
    print("run ->", d)


if __name__ == "__main__":
    main()
