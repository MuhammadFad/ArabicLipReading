"""One-factor-at-a-time hyperparameter sweep (configs/sweep.yaml): short runs, official split, val for selection only.

    python -X utf8 -m src.sweep                      # 7 runs x 8 epochs
    python -X utf8 -m src.sweep --resume             # continue / skip finished runs
    python -X utf8 -m src.sweep --epochs 1 --subset 400   # smoke test

Design: the default config (base_config) is run once; every other run changes exactly one factor to one
non-default value (lr 1e-4 / 1e-3, batch 16, dropout 0.5, SGD+momentum, label smoothing 0.1). The SGD run uses
`sgd_lr` because AdamW's step size is not meaningful for SGD. The test set is never evaluated here.
Outputs: runs/sweep/sweep_results.csv and sweep_results.png.
"""
import argparse
import csv
import json

import yaml

from src.common import PROJECT_ROOT, load_config, load_paths, save_json
from src.train import train_run


def plan(sw, base):
    runs = [("default", None, {})]
    for factor, values in sw["factors"].items():
        for v in values:
            if v == base[factor]:
                continue
            o = {factor: v}
            if factor == "optimizer" and v == "sgd":
                o["lr"] = sw["sgd_lr"]
            runs.append((f"{factor}={v}", factor, o))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="configs/sweep.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--subset", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="*", help="run only these labels, e.g. default lr=0.001")
    a = ap.parse_args()
    sw = yaml.safe_load(open(PROJECT_ROOT / a.sweep, encoding="utf-8"))
    paths = load_paths()
    base = load_config(sw["base_config"], dict(split=sw["split"], epochs=a.epochs or sw["epochs"]))
    out = paths["runs_root"] / ("sweep" + (f"_sub{a.subset}" if a.subset else ""))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, factor, o in plan(sw, base):
        if a.only and label not in a.only:
            continue
        safe = label.replace("=", "-")
        cfg = dict(base, **o, name=f"sweep_{safe}" + (f"_sub{a.subset}" if a.subset else ""),
                   delete_checkpoints_when_done=True)
        done = out / f"{safe}.json"
        if done.exists():
            rows.append(json.load(open(done))); print(f"{label}: done"); continue
        s = train_run(cfg, resume=a.resume, eval_sets={}, smoke_n=a.subset, paths=paths)
        log = list(csv.DictReader(open(paths["runs_root"] / s["run_id"] / "train_log.csv")))
        row = dict(label=label, factor=factor or "-", run_id=s["run_id"], lr=cfg["lr"], batch_size=cfg["batch_size"],
                   dropout=cfg["dropout"], optimizer=cfg["optimizer"], label_smoothing=cfg["label_smoothing"],
                   epochs=cfg["epochs"], best_val_top1=s["best_val_top1"], best_epoch=s["best_epoch"],
                   final_val_top1=float(log[-1]["val_top1"]),
                   mean_epoch_sec=sum(float(r["epoch_sec"]) for r in log) / len(log))
        save_json(row, done)
        rows.append(row)
    with open(out / "sweep_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = range(len(rows))
    ax.bar(xs, [100 * r["best_val_top1"] for r in rows],
           color=["#4c72b0" if r["label"] == "default" else "#999999" for r in rows])
    for x, r in zip(xs, rows):
        ax.text(x, 100 * r["best_val_top1"] + 0.3, f"{100 * r['best_val_top1']:.1f}", ha="center", fontsize=8)
    ax.set_xticks(list(xs)); ax.set_xticklabels([r["label"] for r in rows], rotation=30, ha="right")
    ax.set_ylabel("best val top-1 (%)"); ax.set_title(f"OFAT sweep ({rows[0]['epochs']} epochs, official split, val)")
    fig.tight_layout(); fig.savefig(out / "sweep_results.png", dpi=130); plt.close(fig)
    save_json(dict(sweep=a.sweep, base=sw["base_config"], rows=rows), out / "sweep_summary.json")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
