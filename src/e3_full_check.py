"""Full E3 checks (same pattern as src.e1_full_check, whose cache and resume checks are reused unchanged).
The notebook runs the model check; scripts/E3_full.sh uses --prepare before src.train.

    python -X utf8 -m src.e3_full_check --seed 1
    python -X utf8 -m src.e3_full_check --seed 1 --prepare
"""
import argparse

from src.common import load_config, load_paths
from src.e1_full_check import check_cache, prepare

RECIPE = dict(lr=6e-4, label_smoothing=0.1, dropout=0.2, weight_decay=0.01, mixup_alpha=0.4, batch_size=32,
              boundary_aug=None)


def check_config(c):
    expected = dict(name="E3_lrw_boundary", init="lrw_boundary", modality="video", use_boundary=True, distill=None,
                    split="official", num_classes=100, epochs=30, select="best", eval_every=1, eval_sets=["val"], **RECIPE)
    for k, v in expected.items():
        if c.get(k) != v:
            raise SystemExit(f"STOP: full E3 needs {k}={v}, got {c.get(k)}")
    if int(c.get("aug", {}).get("time_shift_max", 0)) != 0:
        raise SystemExit("STOP: full E3 uses no time-shift augmentation (C28 was not adopted)")
    if (c.get("subset_frac", 1) != 1 or c.get("runs_subdir") or c.get("delete_last_when_done")
            or c.get("delete_checkpoints_when_done")):
        raise SystemExit("STOP: full E3 uses all train rows and keeps both checkpoints under runs/")


def load(config, seed):
    return load_config(config, {"seed": seed, "split": "official", "eval_sets": ["val"]})


def main():
    import torch
    from src.data.dataset import LRWARDataset, split_indices
    from src.train import build_model, run_id_for

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/E3_full.yaml")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    cfg, paths = load(a.config, a.seed), load_paths()
    check_config(cfg)
    i = check_cache(paths)
    if not torch.cuda.is_available():
        raise SystemExit("STOP: select a GPU runtime")
    d = paths["runs_root"] / run_id_for(cfg, "full")
    if a.prepare:
        prepare(paths, cfg, d)  # cache/TCN/training-code revisions, Drive-sync and log/checkpoint consistency
        return
    # One real training clip with its boundary vector, centre crop, no weight update.
    _, labels, _, _ = split_indices(paths, "official")
    ds = LRWARDataset(paths, [i], labels, "video", False, True, False)
    x, _, _, b = ds[0]
    if b.shape != (x.shape[0],) or not 0 < float(b.sum()) < len(b):
        raise SystemExit(f"STOP: boundary vector looks wrong: shape {tuple(b.shape)}, sum {float(b.sum())}")
    model = build_model(cfg, paths).cuda().eval()
    with torch.no_grad():
        y = model(x.unsqueeze(0).cuda(), b.unsqueeze(0).cuda())
    if not model.loaded_from or tuple(y.shape) != (1, 100) or not torch.isfinite(y).all():
        raise SystemExit(f"STOP: check E3 init / output (loaded_from={model.loaded_from}, out {tuple(y.shape)})")
    print(f"3D conv + ResNet-18 + DC-TCN + boundary input, init from {model.loaded_from}")
    print(f"{sum(p.numel() for p in model.parameters()):,} params, {tuple(x.shape)} + boundary {tuple(b.shape)} -> {tuple(y.shape)}")
    print(f"seed {cfg['seed']}, {cfg['epochs']} epochs, bs {cfg['batch_size']}, lr {cfg['lr']}, "
          f"smoothing {cfg['label_smoothing']}, mixup {cfg['mixup_alpha']}, dropout {cfg['dropout']}")
    print("run ->", d)


if __name__ == "__main__":
    main()
