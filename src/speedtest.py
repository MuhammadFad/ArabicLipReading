"""Speed test of the memory-format / cuDNN flags (Pilot D, step 2).

    python -u -X utf8 -m src.speedtest                    # all 4 variants + the 2-epoch accuracy check
    python -u -X utf8 -m src.speedtest --only_speed       # timing only

Variants (E3 config, batch 32, train subset 0.2 / seed 0, AMP, RAM cache, cfg num_workers):
    baseline         channels_last=false cudnn_benchmark=false
    channels_last    channels_last=true  cudnn_benchmark=false
    cudnn_benchmark  channels_last=false cudnn_benchmark=true
    both             channels_last=true  cudnn_benchmark=true
Each variant runs in its own process (cudnn.benchmark is process-global): `warmup` steps (not timed; this is when
cuDNN autotunes) then `steps` timed steps, with GPU utilisation sampled from nvidia-smi every 0.5 s.
Accuracy check: 2-epoch runs on the same subset for baseline (seed 1), the fastest variant (seed 1), and
baseline seed 2 (a seed-noise reference for the same 2-epoch budget). Validation set only.
Outputs: <runs_root>/pilot/speedtest/{<variant>.json, speedtest.csv, accuracy.csv}; training runs in
<runs_root>/pilot/E3_lrw_boundary_official_s{1,2}_speed-<variant>/.
"""
import argparse
import csv
import json
import subprocess
import sys

import numpy as np
import torch

VARIANTS = {"baseline": (False, False), "channels_last": (True, False), "cudnn_benchmark": (False, True),
            "both": (True, True)}


def flags(v):
    cl, cb = VARIANTS[v]
    return [f"channels_last={str(cl).lower()}", f"cudnn_benchmark={str(cb).lower()}"]


def _is_cl(model):
    w = [p for p in model.net.trunk.parameters() if p.dim() == 4 and p.shape[-1] > 1]
    return bool(w) and all(p.is_contiguous(memory_format=torch.channels_last) for p in w)


def one(variant, config, frac, steps, warmup, out_dir, extra=()):
    from src.common import env_info, load_config, load_paths, parse_set, save_json, set_seed
    from src.data.dataset import split_indices, stratified_subset
    from src.train import bench_one, build_model
    cfg = load_config(config, parse_set(list(extra) + flags(variant)) | dict(batch_size=32))
    paths = load_paths()
    set_seed(cfg["seed"], False, cfg["cudnn_benchmark"])
    sp, labels, _, _ = split_indices(paths, "official", cfg["modality"])
    tr = stratified_subset(sp["train"], labels, frac, 0)
    model = build_model(cfg, paths).cuda()
    r = bench_one(cfg, paths, tr, labels, 32, cfg["num_workers"], cfg.get("cache_ram", True), steps=steps,
                  warmup=warmup, model=model)
    r.update(variant=variant, channels_last=cfg["channels_last"], cudnn_benchmark=cfg["cudnn_benchmark"],
             cudnn_benchmark_actual=torch.backends.cudnn.benchmark,
             channels_last_actual=_is_cl(model),
             n_train_subset=int(len(tr)), steps=steps, warmup=warmup, batch_size=32, num_workers=cfg["num_workers"],
             gpu=torch.cuda.get_device_name(0), env=env_info())
    save_json(r, out_dir / f"{variant}.json")
    print(json.dumps({k: v for k, v in r.items() if k != "env"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/E3.yaml")
    ap.add_argument("--subset", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--acc_epochs", type=int, default=2)
    ap.add_argument("--only_speed", action="store_true")
    ap.add_argument("--one", choices=list(VARIANTS))
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides for every variant/run, e.g. num_workers=2")
    a = ap.parse_args()
    from src.common import load_paths
    paths = load_paths()
    out_dir = paths["runs_root"] / "pilot" / "speedtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.one:
        return one(a.one, a.config, a.subset, a.steps, a.warmup, out_dir, a.set)

    py = [sys.executable, "-u", "-X", "utf8"]
    rows = []
    for v in VARIANTS:
        f = out_dir / f"{v}.json"
        if not f.exists():
            print(f"== speed: {v}", flush=True)
            subprocess.run(py + ["-m", "src.speedtest", "--one", v, "--config", a.config, "--subset", str(a.subset),
                                 "--steps", str(a.steps), "--warmup", str(a.warmup), "--set", *a.set], check=True)
        r = json.load(open(f, encoding="utf-8"))
        if not r.get("ok"):
            raise SystemExit(f"{v} failed: {r.get('error')}")
        rows.append(r)
    base = next(r for r in rows if r["variant"] == "baseline")
    keys = ["variant", "channels_last", "cudnn_benchmark", "step_s", "data_s", "compute_s", "speedup_vs_baseline",
            "gpu_util_mean", "gpu_util_max", "peak_alloc_gb", "peak_reserved_gb", "steps", "warmup", "gpu"]
    for r in rows:
        r["speedup_vs_baseline"] = base["step_s"] / r["step_s"]
    with open(out_dir / "speedtest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['variant']:16s} {r['step_s']:.3f} s/step  x{r['speedup_vs_baseline']:.2f}  util {r['gpu_util_mean']:.0f}%"
              f"  peak {r['peak_alloc_gb']:.2f} GB", flush=True)
    low = [r["variant"] for r in rows if (r["gpu_util_mean"] or 0) < 60]
    if low:
        print(f"WARNING: GPU util < 60% for {low} -> STOP condition (input pipeline / I/O bound); check before Pilot D")
    fastest = min(rows, key=lambda r: r["step_s"])["variant"]
    print(f"fastest: {fastest}", flush=True)
    if a.only_speed:
        return

    acc = []
    plan = [("baseline", 1), (fastest, 1), ("baseline", 2)] if fastest != "baseline" else [("baseline", 1), ("baseline", 2)]
    for v, seed in plan:
        tag = f"speed-{v}"
        cmd = py + ["-m", "src.train", "--config", a.config, "--split", "official", "--subset", str(a.subset),
                    "--subset_seed", "0", "--epochs", str(a.acc_epochs), "--runs_subdir", "pilot", "--eval_sets", "val",
                    "--tag", tag, "--resume", "--set", *a.set, *flags(v), f"seed={seed}", "delete_last_when_done=true"]
        rid = f"E3_lrw_boundary_official_s{seed}_{tag}"
        summ = paths["runs_root"] / "pilot" / rid / "summary.json"
        if not summ.exists():
            print(f"== accuracy: {rid}", flush=True)
            subprocess.run(cmd, check=True)
        s = json.load(open(summ, encoding="utf-8"))
        with open(summ.parent / "train_log.csv", newline="") as fh:
            log = list(csv.DictReader(fh))
        acc.append(dict(variant=v, seed=seed, run_id=rid, epochs=a.acc_epochs,
                        val_top1_last=float(log[-1]["val_top1"]), val_top5_last=float(log[-1]["val_top5"]),
                        best_val_top1=s["best_val_top1"], mean_epoch_sec=float(np.mean([float(r["epoch_sec"]) for r in log]))))
    with open(out_dir / "accuracy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(acc[0])); w.writeheader(); w.writerows(acc)
    for r in acc:
        print(f"{r['run_id']}: val top-1 after {r['epochs']} ep {r['val_top1_last']:.4f}  ({r['mean_epoch_sec']:.0f} s/epoch)")


if __name__ == "__main__":
    main()
