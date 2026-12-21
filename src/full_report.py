"""Report for the full runs (E2, E3_c4aug, E4, E5, E5b, E2_c28, E3_c4aug_spk), val only. Read the files written by src.train / src.teacher.
Adapted from src.e1_full_report / src.e3_full_report (same checks, outputs and zip).

    python -X utf8 -m src.full_report --exp E5 --run_dir runs/E5_lrw_boundary_kd_official_s1_full

Writes reports/results/<run_id>/: <exp>_full.md, <exp>_full_runs.csv, <exp>_full_curves.png and a small zip
for the local write-up. Weights, TensorBoard events, raw logits and teacher logits stay in runs/<run_id>/.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src.common import load_paths
from src.e1_full_check import COUNTS
from src.full_check import check_config

TITLE = dict(
    E2="E2 • Full training, LRW video init, no boundary input",
    E3_c4aug="E3 + C4 augmentation • Full training, LRW video+boundary init, boundary input, boundary jitter + time shift",
    E4="E4 • Full audio teacher, LRW audio+boundary init, boundary input",
    E5="E5 • Full training, E3 + audio-to-visual distillation from the E4 teacher",
    E5b="E5b • Full training, E3 + C4 augmentation + audio-to-visual distillation from the E4 teacher",
    E2_c28="E2_c28 • Full training, LRW video init, no boundary input, time-shift augmentation (C28)",
    E3_c4aug_spk="E3 + C4 augmentation on the speaker-independent split • LRW video+boundary init, boundary input, "
                 "boundary jitter + time shift",
)
# clips per part in the cache for each split file (speaker: splits/split_speaker_independent.csv, verified 2026-12-21)
SPLIT_COUNTS = dict(official=COUNTS, speaker=dict(train=14761, val=1818, test=2104))
VAL_CONDITIONS = [("with_timestamps", "true boundary (word-centred window + CSV word boundary)"),
                  ("avg_span", "average span (word-centred window + mean train span)"),
                  ("no_timestamps", "full clip + average span")]
EXP = None


def read_json(f):
    return json.loads(f.read_text(encoding="utf-8"))


def collect(d):
    if not (d / "summary.json").is_file():
        raise SystemExit(f"STOP: {d} has no summary.json yet")
    meta, s = read_json(d / "config.json"), read_json(d / "summary.json")
    c, data = meta["config"], meta["data"]
    check_config(EXP, c)
    m = s["results"].get("val", {})
    COUNTS = SPLIT_COUNTS[c["split"]]
    if (meta["run_id"] != d.name or s["run_id"] != d.name or not meta["model"]["loaded_from"]
            or data["n_train"] != COUNTS["train"] or data["n_val"] != COUNTS["val"] or data.get("smoke_n")
            or data["eval_sets"] != {"val": COUNTS["val"]} or set(s["results"]) != {"val"}
            or s["selected"] != "best.pt" or m.get("n") != COUNTS["val"] or m.get("ckpt_epoch") != s["best_epoch"]):
        raise SystemExit(f"STOP: expected full {EXP}, best.pt, {c['split']} val only")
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
    fig.savefig(out / f"{EXP}_full_curves.png", dpi=130); plt.close(fig)


def describe(d):
    """Experiment-specific lines: inputs, augmentation and teacher, read from the run's own files."""
    c = read_json(d / "config.json")["config"]
    L = [f"Input: {c['modality']}, word-boundary indicator {'on' if c['use_boundary'] else 'off'}."]
    if c.get("boundary_aug"):
        b = c["boundary_aug"]
        L.append(f"Train-time boundary augmentation (C27): p {b['p']}, of which fixed mean span {b['p_fixed']} "
                 f"(span {b.get('span')}), else true boundary jittered by ±{b['jitter_sec']} s.")
    if c.get("aug", {}).get("time_shift_max"):
        L.append(f"Train-time shift (C28): ±{c['aug']['time_shift_max']} frames, edge frames repeated.")
    if c.get("distill"):
        k = c["distill"]
        L.append(f"Distillation: alpha {k['alpha']}, T {k['T']}, label smoothing on the CE term only.")
        tf = d / "teacher_revision.json"
        if tf.exists():
            t = read_json(tf)
            L.append(f"Teacher: `{t['teacher_run']}` (best epoch {t['teacher_epoch']}), logits sha256 `{t['sha256'][:12]}`.")
    elif c["modality"] == "video":
        L.append("No teacher.")
    ti = d / "teacher_logits_info.json"
    if ti.exists():
        t = read_json(ti)
        L.append(f"Teacher logits written for {t['rows_with_targets']:,} train clips (best epoch {t['teacher_epoch']}); "
                 f"top-1 on those clips {t['teacher_train_top1']:.2%} (they are its own training clips).")
    return [x for l in L for x in (l, "")][:-1] if len(L) > 1 else L


def split_section(d):
    """Speaker split: clip, word and speaker-cluster counts per part (written by src.full_check --prepare)."""
    f = d / "split_counts.json"
    if not f.exists():
        return []
    sc = read_json(f)
    L = ["## Split (speaker clusters are unbalanced)", "",
         "No speaker cluster is shared between train, val and test (asserted by `src.full_check`).", "",
         "| Part | Clips | Words | Clips per word (min / median / max) | Speaker clusters | Largest clusters (clips) |",
         "|---|---:|---:|---|---:|---|"]
    for p, x in sc.items():
        top = ", ".join(f"{k}: {v}" for k, v in list(x["clips_per_speaker"].items())[:6])
        L.append(f"| {p} | {x['clips']:,} | {x['words']} | {x['clips_per_word_min']} / {x['clips_per_word_median']:g} / "
                 f"{x['clips_per_word_max']} | {x['speakers']} | {top}{' …' if x['speakers'] > 6 else ''} |")
    return L + [""]


def conditions_section(d):
    """The val timestamp conditions from src.eval_test --split val (best.pt), if present."""
    got = [(cn, desc, read_json(d / f"eval_val_best_{cn}" / "metrics.json")) for cn, desc in VAL_CONDITIONS
           if (d / f"eval_val_best_{cn}" / "metrics.json").exists()]
    if not got:
        return []
    L = ["## Validation under the timestamp conditions (best.pt)", "",
         "| Condition | Top-1 | Top-5 | Macro precision | Macro recall | Macro F1 |", "|---|---:|---:|---:|---:|---:|"]
    for cn, desc, m in got:
        L.append(f"| {desc} | {m['top1']:.2%} | {m['top5']:.2%} | {m['macro_precision']:.2%} | {m['macro_recall']:.2%} | "
                 f"{m['macro_f1']:.2%} |")
    span = got[0][2].get("assumed_span")
    if span:
        L += ["", f"Average span = mean start / end of the {span['n_train']:,} train clips of this split: "
                  f"{span['start']:.4f} s / {span['end']:.4f} s."]
    return L + [""]


def report(d, reports_root):
    r, log = collect(d)
    meta_init = read_json(d / "config.json")["model"]["loaded_from"]
    out = reports_root / "results" / d.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{EXP}_full_runs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader(); w.writerow(r)
    plot(out, r, log)
    rev = read_json(d / "revisions.json")
    split = read_json(d / "config.json")["config"]["split"]
    md = [f"# {TITLE[EXP]}", "",
          f"{'Official' if split == 'official' else 'Speaker-independent'} split, {r['n_train']:,} train clips, "
          f"{r['n_val']:,} validation clips. Test set held out.",
          f"Word-centred windows, initialised from `{meta_init}`.", *describe(d), "",
          f"Seed {r['seed']}, {r['epochs']} epochs, batch {r['batch_size']}, lr {r['lr']:g}, dropout {r['dropout']}, "
          f"weight decay {r['weight_decay']}, mixup {r['mixup_alpha']}, label smoothing {r['label_smoothing']}.", "",
          "## Validation on best.pt", "",
          "| Epoch | Top-1 | Top-5 | Macro precision | Macro recall | Macro F1 |",
          "|---:|---:|---:|---:|---:|---:|",
          f"| {r['best_epoch']} | {r['val_top1']:.2%} | {r['val_top5']:.2%} | {r['macro_precision']:.2%} | "
          f"{r['macro_recall']:.2%} | {r['macro_f1']:.2%} |", "",
          f"- Best logged val top-1 was {r['best_val_top1']:.2%}. Final epoch reached {r['final_val_top1']:.2%}.",
          f"- New best in the last three epochs? {'Yes' if r['still_rising_last3'] else 'No'}.",
          f"- {r['params']:,} parameters, {r['gpu']}, {r['resumes']} resumes. Logged epochs took "
          f"{r['total_min']:.1f} min excluding checkpoint writes and final evaluation.", "",
          f"![curves]({EXP}_full_curves.png)", "",
          *split_section(d), *conditions_section(d),
          "Training uses mixup and label smoothing. Validation uses clean centre crops and plain cross-entropy.", "",
          f"Run `{d.name}` · initial project commit `{rev['project']}` · TCN `{rev['tcn']}`", ""]
    (out / f"{EXP}_full.md").write_text("\n".join(md), encoding="utf-8")

    # Only the logs, report and validation outputs needed for the write-up.
    dest = out / f"{d.name}_results.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name in ("config.json", "summary.json", "train_log.csv", "data_indices.npz", "revisions.json"):
            z.write(d / name, name)
        for name in ("teacher_logits_info.json", "teacher_revision.json", "split_counts.json"):  # E4/E5/speaker only
            if (d / name).exists():
                z.write(d / name, name)
        for cn, _ in VAL_CONDITIONS:  # src.eval_test --split val outputs, if they were run
            for name in ("metrics.json", "per_word_accuracy.csv", "confused_pairs.csv", "confusion_matrix.png"):
                if (d / f"eval_val_best_{cn}" / name).exists():
                    z.write(d / f"eval_val_best_{cn}" / name, f"eval_val_best_{cn}/{name}")
        for name in ("metrics.json", "classification_report.txt", "confusion_matrix.csv", "confusion_matrix.png",
                     "per_word_accuracy.csv", "confused_pairs.csv"):
            z.write(d / "eval_val_best" / name, f"eval_val_best/{name}")
        for name in (f"{EXP}_full.md", f"{EXP}_full_runs.csv", f"{EXP}_full_curves.png"):
            z.write(out / name, name)
    os.replace(tmp, dest)
    print(f"{d.name} best epoch {r['best_epoch']}, val top-1 {r['val_top1']:.2%}, macro F1 {r['macro_f1']:.2%}")
    print("->", dest)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(TITLE))
    ap.add_argument("--run_dir", type=Path, required=True)
    a = ap.parse_args()
    EXP = a.exp
    report(a.run_dir, load_paths()["reports_root"])
