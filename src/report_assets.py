"""Report assets from logged runs only (nothing typed in by hand). Re-run any time; test columns fill in once
src.eval_test has written eval_test_best_* folders.

    python -X utf8 -m src.report_assets

Reads runs/<run>/ (config.json, summary.json, train_log.csv, eval_val_best/, eval_test_best_<condition>/),
runs/pilot/ (pilot runs + timestamp_free/results.csv) and runs/cv_*/cv_summary.json. Writes reports/results/assets/:
  report_assets.md            every table below, with figure captions
  model_table.csv             all main models x {val, test} x {with timestamps, average span, no timestamps}
  ablation_val.png            Baseline, E1, E2, E3, E3 + C4, E5, E5b (whichever exist), val, with vs without timestamps
  ablation_test.png           the same on test (only once test results exist)
  curves/<run>.png            train / val top-1 and loss per epoch (train on mixup inputs: see caption)
  confusion/<run>_<part>.png  row-normalised confusion matrices (copied from the run's eval folder)
  confused_pairs_<run>.csv    top-20 confused word pairs (val; test when present)
  per_word_<run>.csv/.png     per-word accuracy, sorted
  pilot_study.csv             every pilot run: what changed and its best val top-1
  cv.csv, speaker.csv         CV summaries and speaker-independent models (when present)
src/report_plots.py (the Phase-0 table) is unchanged.
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from src.common import load_paths

MIXUP_NOTE = ("Train top-1 is measured on mixup-augmented inputs (two clips blended, credit split by the mixing "
              "weight), so it typically sits below the clean validation curve; the train loss also includes mixup and "
              "label smoothing (which raises its floor), while val uses plain cross-entropy. The val-above-train "
              "pattern is expected and is not underfitting.")
CONDS = ("with_timestamps", "avg_span", "no_timestamps")
COND_LABEL = dict(with_timestamps="with timestamps", avg_span="average span", no_timestamps="no timestamps")
ORDER = ["Baseline", "E1", "E2", "E3", "E3 + C4", "E5", "E5b"]


def label(d, c):
    n = c.get("name", "")
    base = {"E_Baseline": "Baseline", "E1_random": "E1", "E2_lrw_video": "E2", "E3_lrw_boundary": "E3",
            "E4_audio_teacher": "E4 (audio teacher)", "E5_lrw_boundary_kd": "E5"}.get(n, n)
    if "c4aug" in d.name:
        base = "E3 + C4"
    if n.startswith("E5b") or "E5b" in d.name:
        base = "E5b"
    return base + (f" (seed {c['seed']})" if c.get("seed", 1) != 1 else "") + (" [speaker]" if c.get("split") == "speaker" else "")


def jload(f):
    return json.loads(Path(f).read_text(encoding="utf-8"))


def main_runs(runs_root):
    out = []
    for d in sorted(Path(runs_root).iterdir()):
        if not d.is_dir() or not (d / "config.json").exists() or "smoke" in d.name or d.name.startswith("cv_"):
            continue
        meta = jload(d / "config.json")
        c = meta["config"]
        if meta.get("data", {}).get("smoke_n") or c.get("subset_frac", 1) != 1 or "_full" not in d.name:
            continue
        out.append(dict(dir=d, id=d.name, cfg=c, label=label(d, c),
                        summary=jload(d / "summary.json") if (d / "summary.json").exists() else None))
    return out


def val_conditions(paths):
    """run -> condition -> (top1, top5) from the logged timestamp-free val evaluation."""
    f = paths["runs_root"] / "pilot" / "timestamp_free" / "results.csv"
    res = {}
    if not f.exists():
        return res
    m = {("word_centred", "true"): "with_timestamps", ("word_centred", "fixed"): "avg_span",
         ("full_clip_centre", "fixed"): "no_timestamps", ("word_centred", "none"): "with_timestamps",
         ("full_clip_centre", "none"): "no_timestamps"}
    for r in csv.DictReader(open(f, newline="", encoding="utf-8")):
        k = m.get((r["window"], r["boundary"]))
        if k:
            res.setdefault(r["run"], {})[k] = dict(top1=float(r["top1"]), top5=float(r["top5"]))
    return res


def test_conditions(d):
    out = {}
    for cn in CONDS:
        f = d / f"eval_test_best_{cn}" / "metrics.json"
        if f.exists():
            j = jload(f)
            out[cn] = dict(top1=j["top1"], top5=j["top5"], macro_f1=j["macro_f1"])
    return out


def plot_curves(run_id, log, out, plt):
    ep = [int(x["epoch"]) for x in log]
    v = [(e, 100 * float(x["val_top1"])) for e, x in zip(ep, log) if x["val_top1"] not in ("", "nan")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(ep, [100 * float(x["train_top1"]) for x in log], "--", label="train (mixup inputs)")
    if v:
        a1.plot(*zip(*v), label="val (clean)")
    a1.set_xlabel("epoch"); a1.set_ylabel("top-1 (%)"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(ep, [float(x["train_loss"]) for x in log], "--", label="train (mixup, smoothing)")
    vl = [(e, float(x["val_loss"])) for e, x in zip(ep, log) if x["val_loss"] not in ("", "nan")]
    if vl:
        a2.plot(*zip(*vl), label="val (plain CE)")
    a2.set_xlabel("epoch"); a2.set_ylabel("loss"); a2.legend(); a2.grid(alpha=.3)
    fig.suptitle(run_id, fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def ablation(models, key, part, out, plt):
    xs = [l for l in ORDER if l in models]
    if not xs:
        return False
    fig, ax = plt.subplots(figsize=(1.35 * len(xs) + 2, 4.2))
    w = 0.38
    for j, (cn, col) in enumerate([("with_timestamps", "#4c72b0"), ("no_timestamps", "#dd8452")]):
        vals = [100 * models[l][key].get(cn, {}).get("top1", np.nan) for l in xs]
        bars = ax.bar(np.arange(len(xs)) + (j - 0.5) * w, vals, w, color=col, label=COND_LABEL[cn])
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)
    lo = np.nanmin([100 * models[l][key].get(cn, {}).get("top1", np.nan) for l in xs for cn in CONDS])
    ax.set_ylim(max(0, lo - 8), 100); ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs)
    ax.set_ylabel(f"{part} top-1 (%)"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Ablation, official split, {part} (one seed each)", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    return True


def pilot_study(paths):
    rows = []
    pr = paths["runs_root"] / "pilot"
    for d in sorted(pr.glob("*_pilot*")):
        if not (d / "config.json").exists() or not (d / "summary.json").exists():
            continue
        meta, s = jload(d / "config.json"), jload(d / "summary.json")
        c = meta["config"]
        tag = d.name.split("_pilot", 1)[1]
        rows.append(dict(pilot=tag[0], run=d.name, model=d.name.split("_")[0], init=c["init"], boundary_input=c["use_boundary"] and not c.get("zero_boundary"),
                         subset=meta["data"].get("subset_frac"), epochs=c["epochs"], seed=c["seed"], lr=c["lr"],
                         dropout=c["dropout"], weight_decay=c["weight_decay"], mixup=c["mixup_alpha"],
                         label_smoothing=c.get("label_smoothing", 0), boundary_aug=bool(c.get("boundary_aug")),
                         time_shift=c.get("aug", {}).get("time_shift_max", 0), best_val_top1=s["best_val_top1"],
                         best_epoch=s["best_epoch"]))
    return rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = load_paths()
    out = paths["reports_root"] / "results" / "assets"
    for sub in ("curves", "confusion"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    runs = main_runs(paths["runs_root"])
    vc = val_conditions(paths)
    models, table = {}, []
    for r in runs:
        d, c = r["dir"], r["cfg"]
        v = dict(vc.get(r["id"], {}))
        if "with_timestamps" not in v and r["summary"] and "val" in r["summary"]["results"]:
            v["with_timestamps"] = dict(top1=r["summary"]["results"]["val"]["top1"], top5=r["summary"]["results"]["val"]["top5"])
        t = test_conditions(d)
        models[r["label"]] = dict(val=v, test=t, run=r)
        for part, src in (("val", v), ("test", t)):
            for cn in CONDS:
                if cn in src:
                    table.append(dict(model=r["label"], run=r["id"], split=c["split"], modality=c["modality"], part=part,
                                      condition=cn, top1=src[cn]["top1"], top5=src[cn]["top5"]))
    with open(out / "model_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "run", "split", "modality", "part", "condition", "top1", "top5"])
        w.writeheader(); w.writerows(table)
    off = {l: m for l, m in models.items() if m["run"]["cfg"]["split"] == "official" and m["run"]["cfg"]["modality"] == "video"}
    have_val = ablation(off, "val", "val", out / "ablation_val.png", plt)
    have_test = ablation(off, "test", "test", out / "ablation_test.png", plt) if any(m["test"] for m in off.values()) else False

    # curves: every main run and every pilot run with a train log
    curve_runs = [r["dir"] for r in runs] + sorted(p for p in (paths["runs_root"] / "pilot").glob("*_pilot*") if p.is_dir())
    n_curves = 0
    for d in curve_runs:
        f = d / "train_log.csv"
        if f.exists():
            plot_curves(d.name, list(csv.DictReader(open(f))), out / "curves" / f"{d.name}.png", plt); n_curves += 1

    # confusion matrices, confused pairs, per-word accuracy (val; test when present)
    per_word_done = []
    for l, m in models.items():
        d = m["run"]["dir"]
        if not (d / "eval_val_best").exists():  # only best.pt + config local: use the run's results zip if present
            z = next(d.glob("*_results.zip"), None)
            if z:
                import zipfile
                with zipfile.ZipFile(z) as zf:
                    for n in zf.namelist():
                        if n.startswith("eval_val_best/"):
                            (d / n).parent.mkdir(parents=True, exist_ok=True)
                            (d / n).write_bytes(zf.read(n))
        for part, ev in (("val", d / "eval_val_best"), ("test", d / "eval_test_best_with_timestamps")):
            if (ev / "confusion_matrix.png").exists():
                shutil.copy(ev / "confusion_matrix.png", out / "confusion" / f"{d.name}_{part}.png")
            if (ev / "confused_pairs.csv").exists():
                shutil.copy(ev / "confused_pairs.csv", out / f"confused_pairs_{d.name}_{part}.csv")
            pw = ev / "per_word_accuracy.csv"
            if pw.exists():
                rows = sorted(csv.DictReader(open(pw, encoding="utf-8-sig")), key=lambda r: float(r["accuracy"] or 0))
                with open(out / f"per_word_{d.name}_{part}.csv", "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
                fig, ax = plt.subplots(figsize=(14, 3.8))
                ax.bar(range(len(rows)), [100 * float(r["accuracy"] or 0) for r in rows], color="#4c72b0")
                ax.set_xlabel("word (sorted by accuracy; names in the CSV)"); ax.set_ylabel(f"{part} accuracy (%)")
                ax.set_title(f"{l}: per-word {part} accuracy, sorted", fontsize=10); ax.grid(axis="y", alpha=.3)
                fig.tight_layout(); fig.savefig(out / f"per_word_{d.name}_{part}.png", dpi=110); plt.close(fig)
                per_word_done.append((l, d.name, part, rows))

    pil = pilot_study(paths)
    if pil:
        with open(out / "pilot_study.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pil[0])); w.writeheader(); w.writerows(pil)
    cvs = [jload(f) for f in sorted(paths["runs_root"].glob("cv_*/cv_summary.json"))]
    spk = [m for m in models.values() if m["run"]["cfg"]["split"] == "speaker"]

    # ----- markdown
    pc = lambda x: "—" if x is None else f"{100 * x:.2f}"
    L = ["# Report assets (generated by src/report_assets.py from runs/)", "",
         "Every number is read from a logged run. Val = official validation split (used for model selection);",
         "test columns appear only after `src.eval_test --split test` has run. One seed per model unless marked.", "",
         "## Main models (top-1 %)", "",
         "| model | split | val: with timestamps | val: average span | val: no timestamps | test: with timestamps | "
         "test: average span | test: no timestamps |", "|---|---|---|---|---|---|---|---|"]
    for l in ORDER + sorted(set(models) - set(ORDER)):
        if l not in models:
            continue
        m = models[l]
        g = lambda part, cn: pc(m[part].get(cn, {}).get("top1"))
        L.append(f"| {l} | {m['run']['cfg']['split']} | " + " | ".join(g("val", cn) for cn in CONDS) + " | "
                 + " | ".join(g("test", cn) for cn in CONDS) + " |")
    L += ["", "With timestamps: word-centred window (+ true boundary for boundary models). Average span: same window,",
          "boundary = mean train word span. No timestamps: the full clip (+ average span for boundary models). Models",
          "without a boundary input have no average-span condition. E4 is the audio teacher (audio input)."]
    if have_val:
        L += ["", "![ablation, val](ablation_val.png)", "",
              "*Figure: ablation on the official split, val top-1 with and without timestamps (one seed each).*"]
    if have_test:
        L += ["", "![ablation, test](ablation_test.png)", "", "*Figure: the same on the test split.*"]
    L += ["", "## Training curves", "", f"{n_curves} runs in `curves/`. *Caption for every curve figure:* {MIXUP_NOTE}"]
    L += ["", "## Confusions", ""]
    for l, m in models.items():
        f = out / f"confused_pairs_{m['run']['id']}_val.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))[:20]
        L += [f"### {l}: top-20 confused pairs (val)", "", "| word A | word B | A→B | B→A | total |", "|---|---|---|---|---|"]
        L += [f"| {r['word_a']} | {r['word_b']} | {r['a_as_b']} | {r['b_as_a']} | {r['total']} |" for r in rows]
        L += ["", f"Confusion matrix: `confusion/{m['run']['id']}_val.png`.", ""]
    if per_word_done:
        L += ["## Per-word accuracy (lowest 10, val)", ""]
        for l, rid, part, rows in per_word_done:
            if part != "val":
                continue
            L.append(f"- **{l}**: " + ", ".join(f"{r['word']} {100 * float(r['accuracy'] or 0):.0f}%" for r in rows[:10])
                     + f" (full list `per_word_{rid}_val.csv`)")
        L.append("")
    L += ["## Hyperparameter study (pilots, val top-1 %)", ""]
    if pil:
        L += ["| pilot | model | run | boundary input | subset | epochs | seed | lr | dropout | wd | mixup | LS | b-aug | shift | best val (epoch) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['pilot']} | {r['model']} | {r['run'].split('_pilot', 1)[1]} | {'yes' if r['boundary_input'] else 'no'} | {r['subset']} | {r['epochs']} | {r['seed']} | {r['lr']:g} | "
              f"{r['dropout']} | {r['weight_decay']} | {r['mixup']} | {r['label_smoothing']} | {'yes' if r['boundary_aug'] else ''} | "
              f"{r['time_shift'] or ''} | {pc(r['best_val_top1'])} ({r['best_epoch']}) |" for r in pil]
        L += ["", "Only pilot runs whose folders are in runs/pilot/ appear (Pilot A/B runs not downloaded are missing).", ""]
    else:
        L += ["no pilot runs found", ""]
    L += ["## Cross-validation", ""]
    if cvs:
        L += ["| cv | folds | epochs | pool | top-1 mean ± std | top-5 | macro-F1 |", "|---|---|---|---|---|---|---|"]
        for s in cvs:
            f = lambda k: f"{100 * s[k]['mean']:.2f} ± {100 * s[k]['std']:.2f}"
            L.append(f"| {s['cv']}{' (smoke subset)' if s.get('subset') else ''} | {s['folds']} | {s['epochs']} | "
                     f"{s.get('n_pool')} | {f('top1')} | {f('top5')} | {f('macro_f1')} |")
        with open(out / "cv.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["cv", "folds", "epochs", "subset", "top1_mean", "top1_std", "top5_mean", "macro_f1_mean"])
            for s in cvs:
                w.writerow([s["cv"], s["folds"], s["epochs"], s.get("subset"), s["top1"]["mean"], s["top1"]["std"],
                            s["top5"]["mean"], s["macro_f1"]["mean"]])
    else:
        L.append("no CV summaries yet")
    L += ["", "## Speaker-independent split", ""]
    if spk:
        L += ["| model | val: with timestamps | val: no timestamps | test: with timestamps | test: no timestamps |",
              "|---|---|---|---|---|"]
        L += [f"| {m['run']['label']} | {pc(m['val'].get('with_timestamps', {}).get('top1'))} | "
              f"{pc(m['val'].get('no_timestamps', {}).get('top1'))} | {pc(m['test'].get('with_timestamps', {}).get('top1'))} | "
              f"{pc(m['test'].get('no_timestamps', {}).get('top1'))} |" for m in spk]
        with open(out / "speaker.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["model", "run"]); w.writerows([[m["run"]["label"], m["run"]["id"]] for m in spk])
    else:
        L.append("no speaker-split runs yet")
    (out / "report_assets.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(models)} main models, {n_curves} curve figures, {len(pil)} pilot runs, {len(cvs)} CV summaries, "
          f"{len(spk)} speaker-split models -> {out}")


if __name__ == "__main__":
    main()
