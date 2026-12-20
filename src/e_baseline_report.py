"""E_Baseline on the full official train split, val only. Read the files written by src.e_baseline.

    python -X utf8 -m src.e_baseline_report --run_dir runs/E_Baseline_official_s1_full

Writes reports/results/<run_id>/: E_Baseline.md, E_Baseline_runs.csv, E_Baseline_curves.png and a small zip
for the local write-up. Weights, TensorBoard events and raw logits stay in runs/<run_id>/.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src.common import load_paths
from src.e_baseline import COUNTS, check_config


def read_json(f):
    return json.loads(f.read_text(encoding="utf-8"))


def collect(d):
    if not (d / "summary.json").is_file():
        raise SystemExit(f"STOP: {d} has no summary.json yet")
    meta, s = read_json(d / "config.json"), read_json(d / "summary.json")
    c, data = meta["config"], meta["data"]
    check_config(c)
    m = s["results"].get("val", {})
    if (d.name != "E_Baseline_official_s1_full" or meta["run_id"] != d.name or s["run_id"] != d.name or meta["model"]["loaded_from"] is not None
            or data["n_train"] != COUNTS["train"] or data["n_val"] != COUNTS["val"] or data.get("smoke_n")
            or data["eval_sets"] != {"val": COUNTS["val"]} or set(s["results"]) != {"val"}
            or s["selected"] != "best.pt" or m.get("n") != COUNTS["val"] or m.get("ckpt_epoch") != s["best_epoch"]):
        raise SystemExit("STOP: expected full E_Baseline, best.pt, official val only")
    with open(d / "train_log.csv", newline="") as f:
        log = list(csv.DictReader(f))
    if [int(r["epoch"]) for r in log] != list(range(1, c["epochs"] + 1)):
        raise SystemExit("STOP: train_log.csv has missing or repeated epochs. Check Drive sync.")
    v = [float(r["val_top1"]) for r in log]
    if (not all(np.isfinite(float(r[k])) for r in log for k in ("train_loss", "val_loss", "train_top1", "val_top1", "val_top5"))
            or int(np.argmax(v)) + 1 != s["best_epoch"] or not np.isclose(max(v), s["best_val_top1"])):
        raise SystemExit("STOP: check the epoch log against summary.json")
    # The final evaluation reloads best.pt. Keep that score separate from the per-epoch selection score.
    secs = sum(float(r["epoch_sec"]) for r in log)
    row = dict(run_id=d.name, seed=c["seed"], n_train=data["n_train"], n_val=m["n"], epochs=len(log),
               lr=c["lr"], batch_size=c["batch_size"], dropout=c["dropout"], weight_decay=c["weight_decay"],
               mixup_alpha=c["mixup_alpha"], label_smoothing=c["label_smoothing"], best_epoch=s["best_epoch"],
               best_val_top1=max(v), final_val_top1=v[-1], val_top1=m["top1"], val_top5=m["top5"],
               macro_precision=m["macro_precision"], macro_recall=m["macro_recall"], macro_f1=m["macro_f1"],
               still_rising_last3=max(v[-3:]) > max(v[:-3]), mean_epoch_sec=secs / len(log), total_min=secs / 60,
               gpu=meta["env"]["gpu"], params=meta["model"]["params"], resumes=len(meta["resumed"]))
    return row, log


def plot(out, row, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [int(r["epoch"]) for r in log]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, key, scale, ylabel in [(a1, "top1", 100, "top-1 (%)"), (a2, "loss", 1, "loss")]:
        a.plot(ep, [scale * float(r[f"train_{key}"]) for r in log], label="train (mixup)")
        a.plot(ep, [scale * float(r[f"val_{key}"]) for r in log], label="val")
        a.axvline(row["best_epoch"], color="0.45", ls="--", lw=1, label=f"best val @ {row['best_epoch']}")
        a.set_xlabel("epoch"); a.set_ylabel(ylabel); a.grid(alpha=.3); a.legend()
    fig.suptitle(row["run_id"]); fig.tight_layout()
    fig.savefig(out / "E_Baseline_curves.png", dpi=130); plt.close(fig)


def report(d, reports_root):
    r, log = collect(d)
    out = reports_root / "results" / d.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "E_Baseline_runs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader(); w.writerow(r)
    plot(out, r, log)
    rev = read_json(d / "revisions.json")
    md = ["# E_Baseline • Daou et al. visual-only baseline", "",
          f"Official split, {r['n_train']:,} train clips, {r['n_val']:,} validation clips. Test set held out.",
          "3D conv + ResNet-18 + four MS-TCN blocks, random init, no boundary channel or teacher.", "",
          f"AdamW, cosine decay per step without warmup. Seed {r['seed']}, {r['epochs']} epochs, batch {r['batch_size']}, lr {r['lr']:g}, dropout {r['dropout']}, "
          f"weight decay {r['weight_decay']}, mixup {r['mixup_alpha']}, label smoothing {r['label_smoothing']}.", "",
          "## Comparison protocol", "",
          "[Daou et al. (2025), Table 7](https://doi.org/10.3390/technologies13010026) reports 83.45% for "
          "VO and 85.85% for FusionNet. Only VO is implemented here. Those published scores are reference "
          "values. The table below shows validation on this project's filtered split.", "",
          "The paper used 2,000 epochs. We use 30 to match E1 and train on the same 29-frame word-centred cache. "
          "Durations control training crops only. PReLU, dropout, mixup and the branch widths follow the "
          "[released code](https://github.com/crns-smartvision/lrwar). Batch 32 follows the article. "
          "The public fusion config lists 10. AMP and the per-step schedule follow the project workflow.", "",
          "E1 uses a different training recipe too, so the score difference cannot be attributed to the "
          "temporal architecture alone.", "",
          "## Validation on best.pt", "",
          "| Epoch | Top-1 | Top-5 | Macro precision | Macro recall | Macro F1 |",
          "|---:|---:|---:|---:|---:|---:|",
          f"| {r['best_epoch']} | {r['val_top1']:.2%} | {r['val_top5']:.2%} | {r['macro_precision']:.2%} | "
          f"{r['macro_recall']:.2%} | {r['macro_f1']:.2%} |", "",
          f"- Best logged val top-1 was {r['best_val_top1']:.2%}. Final epoch reached {r['final_val_top1']:.2%}.",
          f"- New best in the last three epochs? {'Yes' if r['still_rising_last3'] else 'No'}.",
          f"- {r['params']:,} parameters, {r['gpu']}, {r['resumes']} resumes. Logged epochs took "
          f"{r['total_min']:.1f} min excluding checkpoint writes and final evaluation.", "",
          "![E_Baseline curves](E_Baseline_curves.png)", "",
          "Training uses variable-length crops, horizontal flips and mixup. Validation uses clean centre crops and plain cross-entropy.", "",
          f"Run `{d.name}` · initial project commit `{rev['project']}` · reference `{rev['reference']}`", ""]
    (out / "E_Baseline.md").write_text("\n".join(md), encoding="utf-8")

    # Only the logs, report and validation outputs needed for the write-up.
    dest = out / f"{d.name}_results.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name in ("config.json", "summary.json", "train_log.csv", "data_indices.npz", "revisions.json"):
            z.write(d / name, name)
        for name in ("metrics.json", "classification_report.txt", "confusion_matrix.csv", "confusion_matrix.png",
                     "per_word_accuracy.csv", "confused_pairs.csv"):
            z.write(d / "eval_val_best" / name, f"eval_val_best/{name}")
        for name in ("E_Baseline.md", "E_Baseline_runs.csv", "E_Baseline_curves.png"):
            z.write(out / name, name)
    os.replace(tmp, dest)
    print(f"{d.name} best epoch {r['best_epoch']}, val top-1 {r['val_top1']:.2%}, macro F1 {r['macro_f1']:.2%}")
    print("->", dest)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=Path, required=True)
    report(ap.parse_args().run_dir, load_paths()["reports_root"])
