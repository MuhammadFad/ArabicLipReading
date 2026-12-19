"""Pilot C report -> <reports_root>/pilot/pilot_C.md, pilot_C_epochs.csv, pilot_C_timestamp_free.csv.

    python -X utf8 -m src.pilot_c_report

Reads only logged files: runs/pilot/<run>/train_log.csv (Pilot C runs and, if present, the Pilot B reference
E3_lrw_boundary_official_s1_pilotB_lr2), runs/pilot/timestamp_free/results.csv. The recommendation section is
read from <reports_root>/pilot/pilot_C_recommendation.md if present.
"""
import csv
import math

import numpy as np

from src.common import load_paths

PC = [("E3_lrw_boundary_official_s1_pilotC1_dropout0.1", "C1: dropout 0.1, seed 1"),
      ("E3_lrw_boundary_official_s2_pilotC2_seed2", "C2: dropout 0.2, seed 2"),
      ("E3_lrw_boundary_official_s1_pilotC3_baug0.5", "C3: dropout 0.2, seed 1, boundary augmentation p 0.5"),
      ("E3_lrw_boundary_official_s1_pilotC4_baug_tshift3", "C4: C3 + time shift ±3, seed 1"),
      ("E3_lrw_boundary_official_s2_pilotC4_baug_tshift3", "C4: C3 + time shift ±3, seed 2")]
REF = ("E3_lrw_boundary_official_s1_pilotB_lr2", "Pilot B lr2: dropout 0.2, seed 1 (reference)")
WIN = ["word_centred", "fixed_centre", "full_clip_centre"]
NICE = {"E2_lrw_video_official_s1_pilotA": "E2 (LRW video init, no boundary) - Pilot A",
        "E3_lrw_boundary_official_s1_pilotA": "E3 lr 3e-4 - Pilot A (10 ep)",
        "E3_lrw_boundary_official_s1_pilotB_base": "E3 lr 3e-4 - Pilot B base (8 ep)",
        "E3_lrw_boundary_official_s1_pilotB_lr2": "E3 lr 6e-4 - Pilot B lr2 (8 ep)",
        "E3_lrw_boundary_official_s1_pilotB_boundary_off": "E3 trained with zero boundary - Pilot B boundary_off",
        "E3_lrw_boundary_official_s1_pilotC1_dropout0.1": "E3 lr 6e-4 dropout 0.1 - Pilot C1",
        "E3_lrw_boundary_official_s2_pilotC2_seed2": "E3 lr 6e-4 seed 2 - Pilot C2",
        "E3_lrw_boundary_official_s1_pilotC3_baug0.5": "E3 lr 6e-4 + boundary augmentation - Pilot C3",
        "E3_lrw_boundary_official_s1_pilotC4_baug_tshift3": "E3 + boundary aug + time shift ±3 - Pilot C4 seed 1",
        "E3_lrw_boundary_official_s2_pilotC4_baug_tshift3": "E3 + boundary aug + time shift ±3 - Pilot C4 seed 2"}


def log_of(d):
    with open(d / "train_log.csv", newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    paths = load_paths()
    pr = paths["runs_root"] / "pilot"
    out = paths["reports_root"] / "pilot"; out.mkdir(parents=True, exist_ok=True)
    L = ["# Pilot C: dropout + seed check, and timestamp-free evaluation", "",
         "All numbers are read from `runs/pilot/`. Validation split only; the test split was not evaluated.", ""]

    # ---- part 1
    runs, ep_rows = [], []
    for rid, desc in PC + [REF]:
        d = pr / rid
        if not (d / "train_log.csv").exists():
            runs.append(dict(run=rid, desc=desc, missing=True)); continue
        lg = log_of(d)
        v = [r["val_top1"] for r in lg]
        bi = int(np.nanargmax(v))
        vv = [x for x in v if not math.isnan(x)]
        runs.append(dict(run=rid, desc=desc, missing=False, curve=v, best=v[bi], best_ep=int(lg[bi]["epoch"]),
                         top5=lg[bi]["val_top5"], final=v[-1], done=(d / "summary.json").exists(),
                         rising=len(vv) > 3 and max(vv[-3:]) > max(vv[:-3]),
                         sec=float(np.mean([r["epoch_sec"] for r in lg]))))
        for r in lg:
            ep_rows.append(dict(run=rid, epoch=int(r["epoch"]), val_top1=r["val_top1"], val_top5=r["val_top5"],
                                train_loss=r["train_loss"], epoch_sec=r["epoch_sec"]))
    with open(out / "pilot_C_epochs.csv", "w", newline="") as f:
        if ep_rows:
            w = csv.DictWriter(f, fieldnames=list(ep_rows[0])); w.writeheader(); w.writerows(ep_rows)
    L += ["## 1. Pilot C (E3: LRW boundary init + boundary input, lr 6e-4, 8 epochs, 20 % subset, full val)", "",
          "| run | best val top-1 (epoch) | val top-5 @best | final | still rising | s/epoch | val top-1 by epoch (%) |",
          "|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["missing"]:
            L.append(f"| {r['desc']} | missing | | | | | |"); continue
        L.append(f"| {r['desc']}{'' if r['done'] else ' (partial)'} | {r['best'] * 100:.2f} ({r['best_ep']}) | {r['top5'] * 100:.2f} | "
                 f"{r['final'] * 100:.2f} | {'yes' if r['rising'] else 'no'} | {r['sec']:.0f} | "
                 + ", ".join(f"{x * 100:.1f}" for x in r["curve"]) + " |")
    by = {r["run"]: r for r in runs if not r["missing"]}
    c1, c2, ref = by.get(PC[0][0]), by.get(PC[1][0]), by.get(REF[0])
    L += [""]
    if c2 and ref:
        noise = abs(c2["best"] - ref["best"])
        L += [f"- **Seed noise** (same recipe, seed 1 vs 2): best val {ref['best'] * 100:.2f} vs {c2['best'] * 100:.2f} → "
              f"|Δ| = **{noise * 100:.2f} pp** (final epoch: |Δ| = {abs(c2['final'] - ref['final']) * 100:.2f} pp). Caveat: "
              "seed 1 ran on a Colab T4, seed 2 on the laptop RTX 4060, so the gap also includes hardware / "
              "non-deterministic cuDNN differences; it is a noise estimate for 'rerun the recipe', not pure seed noise."]
        if c1:
            dl = c1["best"] - ref["best"]
            L += [f"- **Dropout 0.1 vs 0.2** (both seed 1): {c1['best'] * 100:.2f} vs {ref['best'] * 100:.2f} → Δ = {dl * 100:+.2f} pp, "
                  f"{'inside' if abs(dl) <= noise else 'outside'} the seed gap ({noise * 100:.2f} pp). (C1 ran on the laptop, the "
                  "reference on Colab.)"]
    L += [""]

    # ---- part 2
    rf = pr / "timestamp_free" / "results.csv"
    tf = list(csv.DictReader(open(rf, newline=""))) if rf.exists() else []
    L += ["## 2. Timestamp-free evaluation (val, best.pt, 88x88 centre crop)", "",
          "Window modes: **word_centred** = training input (29 frames centred on the CSV word centre); "
          "**fixed_centre** = 29 frames centred on the clip centre (no timestamps); **full_clip_centre** = all 29-32 "
          "frames of the clip (no timestamps). Boundary modes (E3 models): **true** = from CSV times; **zero** = all "
          "zeros; **fixed** = the mean train word span (0.329-0.777 s) for every clip. Only a no-timestamp window "
          "*and* a zero/fixed boundary is fully timestamp-free.", ""]
    if tf:
        with open(out / "pilot_C_timestamp_free.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tf[0])); w.writeheader(); w.writerows(tf)
        L += ["| model | boundary | " + " | ".join(f"{w} top-1 / top-5" for w in WIN) + " |", "|---|---|" + "---|" * len(WIN)]
        keyed = {(r["run"], r["boundary"], r["window"]): r for r in tf}
        order = list(dict.fromkeys((r["run"], r["boundary"]) for r in tf))
        for run, b in order:
            cells = []
            for w in WIN:
                r = keyed.get((run, b, w))
                cells.append(f"{float(r['top1']) * 100:.2f} / {float(r['top5']) * 100:.2f}" if r else "n/a")
            L.append(f"| {NICE.get(run, run)} | {b} | " + " | ".join(cells) + " |")
        L += ["", "## 3. Dependence on the true timestamps", "",
              "Reference = the training-time input (word_centred window + true boundary). Drop = reference − "
              "fully timestamp-free setting, in points of val top-1.", "",
              "| model | reference | fixed_centre (best no-timestamp boundary) | full_clip_centre (best no-timestamp boundary) | drop: best timestamp-free |",
              "|---|---|---|---|---|"]
        for run in dict.fromkeys(r["run"] for r in tf):
            rr = [r for r in tf if r["run"] == run]
            refr = next((r for r in rr if r["window"] == "word_centred" and r["boundary"] in ("true", "none", "zero (model)")), None)
            free = [r for r in rr if r["window"] != "word_centred" and r["boundary"] != "true"]
            if not refr or not free:
                continue
            cell = {}
            for w in ("fixed_centre", "full_clip_centre"):
                c = max((r for r in free if r["window"] == w), key=lambda r: float(r["top1"]))
                cell[w] = f"{float(c['top1']) * 100:.2f} ({c['boundary']})"
            bestf = max(free, key=lambda r: float(r["top1"]))
            L.append(f"| {NICE.get(run, run)} | {float(refr['top1']) * 100:.2f} | {cell['fixed_centre']} | {cell['full_clip_centre']} | "
                     f"**{(float(refr['top1']) - float(bestf['top1'])) * 100:+.2f} pp** ({bestf['window']}, {bestf['boundary']}) |")
        L += [""]
    else:
        L += ["missing (run `python -X utf8 -m src.eval_windows`)", ""]

    rec = out / "pilot_C_recommendation.md"
    L += ["## 4. Recommendation", ""] + ([rec.read_text(encoding="utf-8")] if rec.exists() else ["(to be written after reviewing the numbers above)"])
    (out / "pilot_C.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out / "pilot_C.md")


if __name__ == "__main__":
    main()
