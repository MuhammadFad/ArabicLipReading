"""Pilot D report: reads <runs_root>/pilot (Pilot D runs, speedtest/, D1's TTA evals) and writes
<reports_root>/pilot/pilot_D.md, pilot_D_epochs.csv (val top-1/top-5 by epoch), pilot_D_runs.csv (one row per run),
pilot_D_tta.csv, pilot_D_val_curves.png. Numbers come only from the logged files; missing pieces are reported
as missing. The recommendation section is read from <reports_root>/pilot/pilot_D_recommendation.md if present
(written after looking at the results).

    python -X utf8 -m src.pilot_d_report
"""
import csv
import json
import math

import numpy as np

from src.common import load_paths

RUNS = [("pilotD1_ref", 1, "reference: lr 6e-4, dropout 0.2, wd 0.01"), ("pilotD2_lr1.2e-3", 1, "lr 1.2e-3"),
        ("pilotD3_ls0.1", 1, "label smoothing 0.1"), ("pilotD4_mixup0", 1, "mixup off (alpha 0)"),
        ("pilotD5_mixup0.2", 1, "mixup alpha 0.2 (half)"), ("pilotD6_ref_seed2", 2, "reference, seed 2")]
TTA = ["none", "flip", "crops5", "flip_crops5"]


def read_log(d):
    with open(d / "train_log.csv", newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def main():
    paths = load_paths()
    pr = paths["runs_root"] / "pilot"
    out = paths["reports_root"] / "pilot"; out.mkdir(parents=True, exist_ok=True)
    runs, epochs = [], []
    for tag, seed, desc in RUNS:
        d = pr / f"E3_lrw_boundary_official_s{seed}_{tag}"
        if not (d / "train_log.csv").exists():
            runs.append(dict(tag=tag, seed=seed, change=desc, status="missing")); continue
        log = read_log(d)
        cfg = json.load(open(d / "config.json", encoding="utf-8"))
        done = (d / "summary.json").exists()
        v = [r["val_top1"] for r in log]
        vv = [x for x in v if not math.isnan(x)]
        bi = int(np.nanargmax(v))
        rising = len(vv) > 3 and max(vv[-3:]) > max(vv[:-3])
        for r in log:
            epochs.append(dict(run=tag, seed=seed, epoch=int(r["epoch"]), lr=r["lr"], train_loss=r["train_loss"],
                               train_top1=r["train_top1"], val_loss=r["val_loss"], val_top1=r["val_top1"],
                               val_top5=r["val_top5"], epoch_sec=r["epoch_sec"]))
        c = cfg["config"]
        runs.append(dict(tag=tag, seed=seed, change=desc, status="done" if done else f"partial ({len(log)} ep)",
                         lr=c["lr"], label_smoothing=c.get("label_smoothing", 0), mixup_alpha=c.get("mixup_alpha"),
                         n_train=cfg["data"]["n_train"], n_val=cfg["data"]["n_val"],
                         best_val_top1=v[bi], best_epoch=int(log[bi]["epoch"]), val_top5_at_best=log[bi]["val_top5"],
                         final_val_top1=v[-1], final_val_top5=log[-1]["val_top5"], still_rising_last3=rising,
                         mean_epoch_sec=float(np.mean([r["epoch_sec"] for r in log])),
                         total_min=float(sum(r["epoch_sec"] for r in log) / 60)))
    with open(out / "pilot_D_epochs.csv", "w", newline="") as f:
        if epochs:
            w = csv.DictWriter(f, fieldnames=list(epochs[0])); w.writeheader(); w.writerows(epochs)
    rk = ["tag", "seed", "change", "status", "lr", "label_smoothing", "mixup_alpha", "n_train", "n_val", "best_val_top1",
          "best_epoch", "val_top5_at_best", "final_val_top1", "final_val_top5", "still_rising_last3", "mean_epoch_sec",
          "total_min"]
    with open(out / "pilot_D_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rk, extrasaction="ignore"); w.writeheader(); w.writerows(runs)

    by = {r["tag"]: r for r in runs if r["status"] != "missing"}
    d1, d6 = by.get("pilotD1_ref"), by.get("pilotD6_ref_seed2")
    d6_done = bool(d6) and d6["status"] == "done"  # a partial D6 must not be used as a noise estimate
    noise = abs(d1["best_val_top1"] - d6["best_val_top1"]) if d1 and d6_done else None
    noise_final = abs(d1["final_val_top1"] - d6["final_val_top1"]) if d1 and d6_done else None
    # fallback yardstick (approximate): Pilot C rerun noise, pilotB_lr2 (s1, Colab) vs pilotC2_seed2 (s2, laptop), 20% subset
    pc = [pr / "E3_lrw_boundary_official_s1_pilotB_lr2", pr / "E3_lrw_boundary_official_s2_pilotC2_seed2"]
    pc_noise = abs(np.subtract(*[json.load(open(q / "summary.json"))["best_val_top1"] for q in pc])) \
        if all((q / "summary.json").exists() for q in pc) else None
    yard = noise if noise is not None else pc_noise
    n_val = d1["n_val"] if d1 else None
    p = d1["best_val_top1"] if d1 else None
    se_diff = math.sqrt(2 * p * (1 - p) / n_val) if d1 else None  # binomial SE of a difference of two accuracies

    L = ["# Pilot D: E3 (LRW video+boundary init, boundary on), official split, 50% train subset", "",
         "Every number below is read from `runs/pilot/` (train_log.csv, summary.json, eval_val_*/metrics.json,",
         "speedtest/*.json). Validation split only; the test split was not evaluated.", ""]
    if d1:
        c1 = json.load(open(pr / "E3_lrw_boundary_official_s1_pilotD1_ref" / "config.json", encoding="utf-8"))
        L += [f"Train subset: {d1['n_train']} clips (stratified {c1['data']['subset_frac']:.0%}, subset_seed "
              f"{c1['data']['subset_seed']}). Val: {d1['n_val']} clips. {c1['config']['epochs']} epochs, eval every "
              f"{c1['config'].get('eval_every', 1)} epoch(s), batch {c1['config']['batch_size']}, AMP.", ""]
    L += ["## Runs", "", "| run | change vs D1 | seed | status | best val top-1 (epoch) | val top-5 @best | final val top-1 "
          "| Δ best vs D1 | inside seed noise? | still rising (last 3) | s/epoch | min |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["status"] == "missing":
            L.append(f"| {r['tag']} | {r['change']} | {r['seed']} | missing | | | | | | | | |"); continue
        dlt = r["best_val_top1"] - d1["best_val_top1"] if d1 else None
        inside = "—" if r["tag"] in ("pilotD1_ref", "pilotD6_ref_seed2") or yard is None or r["status"] != "done" else \
            ("yes" if abs(dlt) <= yard else "no") + ("" if noise is not None else "*")
        if r["status"] != "done":
            dlt = None
        L.append(f"| {r['tag']} | {r['change']} | {r['seed']} | {r['status']} | {f4(r['best_val_top1'])} ({r['best_epoch']}) "
                 f"| {f4(r['val_top5_at_best'])} | {f4(r['final_val_top1'])} | {'' if dlt is None else f'{dlt * 100:+.2f} pp'} "
                 f"| {inside} | {'yes' if r['still_rising_last3'] else 'no'} | {r['mean_epoch_sec']:.0f} | {r['total_min']:.1f} |")
    L += [""]
    if noise is not None:
        L += ["## Seed noise (D1 vs D6: identical config, seed 1 vs 2)", "",
              f"- best val top-1: {f4(d1['best_val_top1'])} vs {f4(d6['best_val_top1'])} → |Δ| = **{noise * 100:.2f} pp**",
              f"- final-epoch val top-1: {f4(d1['final_val_top1'])} vs {f4(d6['final_val_top1'])} → |Δ| = {noise_final * 100:.2f} pp",
              f"- for scale: binomial SE of a difference of two accuracies at p={p:.3f}, n={n_val}: {se_diff * 100:.2f} pp "
              f"(2 SE = {2 * se_diff * 100:.2f} pp)",
              "- 'inside seed noise' above means |Δ best vs D1| ≤ the D1–D6 gap. Two seeds give a rough noise estimate only.", ""]
    elif d1:
        st = d6["status"] if d6 else "missing"
        L += ["## Seed noise", "",
              f"- **D6 (D1 with seed 2) is not usable: {st}.** It stopped when the Colab runtime quota ran out; Drive kept only "
              "the epochs listed in its train_log.csv (and last.pt from an earlier epoch). It is not used for any comparison.",
              f"- Fallback yardstick (approximate; marked * in the table): the Pilot C rerun noise, pilotB_lr2 (seed 1, Colab T4) "
              f"vs pilotC2_seed2 (seed 2, laptop), 20% subset: |Δ best| = **{pc_noise * 100:.2f} pp**. Different subset size "
              "and hardware, so it is a rough scale, not a measured noise level for this setup." if pc_noise is not None else
              "- no fallback noise estimate available",
              f"- for scale: binomial SE of a difference of two accuracies at p={p:.3f}, n={n_val}: {se_diff * 100:.2f} pp "
              f"(2 SE = {2 * se_diff * 100:.2f} pp)", ""]

    # TTA
    d1dir = pr / "E3_lrw_boundary_official_s1_pilotD1_ref"
    tta = []
    for m in TTA:
        f = d1dir / f"eval_val_best_tta-{m}" / "metrics.json"
        if f.exists():
            j = json.load(open(f, encoding="utf-8"))
            tta.append(dict(mode=m, top1=j["top1"], top5=j["top5"], macro_f1=j["macro_f1"], n=j["n"], ckpt_epoch=j.get("ckpt_epoch")))
    with open(out / "pilot_D_tta.csv", "w", newline="") as f:
        if tta:
            w = csv.DictWriter(f, fieldnames=list(tta[0])); w.writeheader(); w.writerows(tta)
    L += ["## Test-time augmentation (D1 best.pt, val)", ""]
    if tta:
        base = next((t for t in tta if t["mode"] == "none"), None)
        L += ["| TTA | views | val top-1 | gain vs none | val top-5 | macro-F1 |", "|---|---|---|---|---|---|"]
        nv = dict(none=1, flip=2, crops5=5, flip_crops5=10)
        for t in tta:
            g = f"{(t['top1'] - base['top1']) * 100:+.2f} pp" if base else ""
            L.append(f"| {t['mode']} | {nv[t['mode']]} | {f4(t['top1'])} | {g} | {f4(t['top5'])} | {f4(t['macro_f1'])} |")
        L += ["", f"(checkpoint epoch {tta[0]['ckpt_epoch']}; n = {tta[0]['n']}.) TTA gains are on the same checkpoint, so "
              "seed noise does not apply; the binomial SE above is an upper bound on their noise (paired samples).", ""]
    else:
        L += ["missing (no eval_val_best*_tta-*/metrics.json under D1)", ""]

    # speed test
    sd = pr / "speedtest"
    if (sd / "speedtest.csv").exists():
        with open(sd / "speedtest.csv", newline="") as f:
            sp = list(csv.DictReader(f))
        j0 = json.load(open(sd / f"{sp[0]['variant']}.json", encoding="utf-8"))
        L += [f"## Speed test (E3, batch {j0['batch_size']}, {j0['n_train_subset']}-clip train subset, {j0['steps']} timed "
              f"steps after {j0['warmup']} warm-up steps, {j0['num_workers']} workers)", ""]
        L += ["| variant | channels_last | cudnn_benchmark | s/step | speed-up | GPU util mean / max (%) | peak alloc (GB) | peak reserved (GB) |",
              "|---|---|---|---|---|---|---|---|"]
        for r in sp:
            L.append(f"| {r['variant']} | {r['channels_last']} | {r['cudnn_benchmark']} | {float(r['step_s']):.3f} | "
                     f"×{float(r['speedup_vs_baseline']):.2f} | {float(r['gpu_util_mean']):.0f} / {float(r['gpu_util_max']):.0f} | "
                     f"{float(r['peak_alloc_gb']):.2f} | {float(r['peak_reserved_gb']):.2f} |")
        L += ["", f"GPU: {sp[0]['gpu']}", ""]
        if (sd / "accuracy.csv").exists():
            with open(sd / "accuracy.csv", newline="") as f:
                ac = list(csv.DictReader(f))
            L += [f"Accuracy check ({ac[0]['epochs']} epochs, same subset, val):", "",
                  "| variant | seed | val top-1 at the last epoch | val top-5 | s/epoch |", "|---|---|---|---|---|"]
            for r in ac:
                L.append(f"| {r['variant']} | {r['seed']} | {float(r['val_top1_last']):.4f} | {float(r['val_top5_last']):.4f} | "
                         f"{float(r['mean_epoch_sec']):.0f} |")
            L += [""]
    else:
        L += ["## Speed test", "", "missing (no speedtest/speedtest.csv)", ""]

    # plot
    if epochs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for tag, _, desc in RUNS:
            e = [r for r in epochs if r["run"] == tag]
            if e:
                ls = "--" if tag == "pilotD6_ref_seed2" else "-"
                ax[0].plot([r["epoch"] for r in e], [r["val_top1"] for r in e], ls, marker="o", ms=3, label=f"{tag[6:]}")
                ax[1].plot([r["epoch"] for r in e], [r["train_loss"] for r in e], ls, label=f"{tag[6:]}")
        ax[0].set(xlabel="epoch", ylabel="val top-1", title="Pilot D: val top-1"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
        ax[1].set(xlabel="epoch", ylabel="train loss", title="train loss (mixup / LS change its scale)"); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "pilot_D_val_curves.png", dpi=130); plt.close(fig)
        L += ["![val curves](pilot_D_val_curves.png)", ""]

    rec = out / "pilot_D_recommendation.md"
    L += ["## Recommendation for the full-run recipe", ""]
    L += [rec.read_text(encoding="utf-8")] if rec.exists() else ["(to be written after reviewing the numbers above)"]
    (out / "pilot_D.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out / "pilot_D.md")


if __name__ == "__main__":
    main()
