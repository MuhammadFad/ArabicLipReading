"""Final evaluation of best.pt under the timestamp conditions, once per model; plus paired comparisons.

    # smoke test on VAL (writes *_dryrun outputs, no ledger):
    python -X utf8 -m src.eval_test --split val --dry_run --run_dirs runs/E2_lrw_video_official_s1_full ...
    # the real thing, ONCE, after every comparison is fixed on val (needs the test windows, see below):
    python -X utf8 -m src.eval_test --split test --run_dirs runs/E2_... runs/E3_... runs/E3_..._full_c4aug runs/E5_...
    # paired McNemar + bootstrap CI from the saved predictions (no model is run):
    python -X utf8 -m src.eval_test --split test --compare runs/E3_..._full_c4aug runs/E2_...

Conditions (the same names for every model, so any two can be compared):
  with_timestamps  boundary models: word-centred window + true boundary; others: word-centred window
  avg_span         boundary models only: word-centred window (placed by timestamps) + the average train span
  no_timestamps    full clip (every 25 fps frame); boundary models get the average span
The windows come from src.data.build_eval_windows for the run's own split file (official / speaker) and part:
  python -X utf8 -m src.data.build_eval_windows --split official --part test   (and --split speaker for speaker runs)
Per model and condition: <run_dir>/eval_<part>_best_<condition>[_dryrun]/ with metrics.json (top-1, top-5, macro
P/R/F1, date, best.pt sha256), classification_report.txt, confusion_matrix.csv/png, per_word_accuracy.csv,
confused_pairs.csv, predictions.npz. Summary: <reports_root>/results/final_eval/summary_<part>[_dryrun].csv/.md.

Safety: --split is required; --dry_run only with --split val. A run + condition that already has results is
refused (the whole call stops before any model runs) unless --force. Every test evaluation is appended to
<runs_root>/test_eval_ledger.csv (date, run, condition, best.pt sha256, epoch, top-1, forced) so test is evaluated
once. Nothing is selected on the test split: the checkpoint is the run's own best-on-val best.pt.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.common import env_info, load_labels, load_paths, save_json
from src.data.dataset import load_index, split_indices
from src.eval_windows import build_eval_model, load_windows, run_model

CONDITIONS = {True: [("with_timestamps", "word_centred", "true"), ("avg_span", "word_centred", "fixed"),
                     ("no_timestamps", "full_clip_centre", "fixed")],
              False: [("with_timestamps", "word_centred", None), ("no_timestamps", "full_clip_centre", None)]}


def out_dir(run_dir, part, cond, dry):
    return Path(run_dir) / (f"eval_{part}_best_{cond}" + ("_dryrun" if dry else ""))


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_cfg(d):
    meta = json.load(open(Path(d) / "config.json", encoding="utf-8"))
    return meta["config"]


def evaluate(dirs, part, dry, force, paths, limit=None):
    from src.evaluate import compute_metrics, write_outputs
    names = load_labels(paths)
    plan = []
    for d in dirs:
        if not ((d / "best.pt").exists() and (d / "config.json").exists()):
            raise SystemExit(f"STOP: {d} needs best.pt + config.json")
        c = run_cfg(d)
        if c["modality"] != "video" or c.get("zero_boundary"):
            raise SystemExit(f"STOP: {d.name}: final evaluation is for video models with a real boundary input or none")
        conds = CONDITIONS[bool(c["use_boundary"])]
        done = [cn for cn, _, _ in conds if (out_dir(d, part, cn, dry) / "metrics.json").exists()]
        if done and not force:
            raise SystemExit(f"STOP: {d.name} already has {part} results for {done}. Test is evaluated once; "
                             "pass --force only to deliberately redo it (it is recorded in the ledger).")
        plan.append((d, c, conds))
    ledger = paths["runs_root"] / "test_eval_ledger.csv"
    rows, cache = [], {}
    for d, c, conds in plan:
        key = (c["split"], part)
        if key not in cache:
            cache[key] = load_windows(paths, *key)
        wrows, W, Bd, info = cache[key]
        sp, labels_all, _, _ = split_indices(paths, c["split"], "video")
        if set(wrows.tolist()) != set(sp[part].tolist()):
            raise SystemExit(f"STOP: eval windows for {key} do not match the {c['split']} split's {part} rows")
        sel = np.arange(len(wrows)) if not limit else np.arange(min(limit, len(wrows)))
        labels = labels_all[wrows][sel]
        ck_file = d / "best.pt"
        sd = torch.load(ck_file, map_location="cpu", weights_only=False)
        if sd.get("run_id") not in (None, d.name):
            raise SystemExit(f"STOP: {ck_file} belongs to {sd.get('run_id')}")
        sha = sha256(ck_file)
        model = build_eval_model(c, paths)
        model.load_state_dict(sd["model"])
        for cn, w, bm in conds:
            frames, Tl = W[w]
            bnd = Bd[(w, bm)][sel] if bm else None
            lg = run_model(model, frames[sel], None if Tl is None else Tl[sel], bnd, bm is not None)
            m, extra = compute_metrics(lg, labels, names)
            m.update(run_id=d.name, split_type=c["split"], part=part, condition=cn, window=w, boundary=bm or "none",
                     ckpt="best.pt", ckpt_epoch=sd.get("epoch"), ckpt_sha256=sha, dry_run=dry, forced=force,
                     date=time.strftime("%Y-%m-%d %H:%M:%S"), assumed_span=info.get("assumed_span_from_train"))
            od = out_dir(d, part, cn, dry)
            write_outputs(od, m, extra, names, lg, labels, wrows[sel])
            r = dict(run=d.name, init=c["init"], use_boundary=c["use_boundary"], split_type=c["split"], part=part,
                     condition=cn, n=m["n"], top1=m["top1"], top5=m["top5"], macro_precision=m["macro_precision"],
                     macro_recall=m["macro_recall"], macro_f1=m["macro_f1"], ckpt_epoch=sd.get("epoch"))
            rows.append(r)
            print(f"{d.name:44s} {cn:16s} top1 {m['top1']:.4f} top5 {m['top5']:.4f} macroF1 {m['macro_f1']:.4f} "
                  f"(n={m['n']}) -> {od.name}", flush=True)
            if part == "test" and not dry:
                new = not ledger.exists()
                with open(ledger, "a", newline="", encoding="utf-8") as f:
                    wr = csv.writer(f)
                    if new:
                        wr.writerow(["date", "run", "condition", "ckpt_sha256", "ckpt_epoch", "n", "top1", "forced"])
                    wr.writerow([m["date"], d.name, cn, sha, sd.get("epoch"), m["n"], f"{m['top1']:.6f}", force])
        del model
        torch.cuda.empty_cache()
    return rows


def write_summary(rows, part, dry, paths):
    out = paths["reports_root"] / "results" / "final_eval"; out.mkdir(parents=True, exist_ok=True)
    stem = f"summary_{part}" + ("_dryrun" if dry else "")
    f = out / f"{stem}.csv"
    if f.exists():  # keep other runs' rows; replace rows of runs evaluated now
        now = {(r["run"], r["condition"]) for r in rows}
        rows = [r for r in csv.DictReader(open(f, newline="", encoding="utf-8")) if (r["run"], r["condition"]) not in now] + rows
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["run"], {})[r["condition"]] = r
    L = [f"# Final evaluation on {part.upper()}{' (DRY RUN, not test)' if dry else ''}", "",
         "best.pt of each run (selected on val). Top-1 % (top-5 %, macro-F1 %).", "",
         "| run | split | with timestamps | average span (window by timestamps) | no timestamps (full clip) |",
         "|---|---|---|---|---|"]
    cell = lambda r: "—" if r is None else (f"{100 * float(r['top1']):.2f} ({100 * float(r['top5']):.2f}, "
                                            f"{100 * float(r['macro_f1']):.2f})")
    for run, cs in by.items():
        sp = next(iter(cs.values()))["split_type"]
        L.append(f"| {run} | {sp} | {cell(cs.get('with_timestamps'))} | {cell(cs.get('avg_span'))} | "
                 f"{cell(cs.get('no_timestamps'))} |")
    L += ["", "Models without a boundary input have no average-span condition; their 'with timestamps' score uses the",
          "word-centred window (placed by the timestamps) and 'no timestamps' the full clip."]
    (out / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("->", f, "and", out / f"{stem}.md")


def compare(a, b, part, dry, paths, n_boot=10000, seed=0):
    from scipy.stats import binomtest
    out = paths["reports_root"] / "results" / "final_eval"; out.mkdir(parents=True, exist_ok=True)
    res = []
    for cn in ("with_timestamps", "avg_span", "no_timestamps"):
        fa, fb = out_dir(a, part, cn, dry) / "predictions.npz", out_dir(b, part, cn, dry) / "predictions.npz"
        if not (fa.exists() and fb.exists()):
            continue
        A, B = np.load(fa), np.load(fb)
        oa, ob = np.argsort(A["idx"]), np.argsort(B["idx"])
        if not (np.array_equal(A["idx"][oa], B["idx"][ob]) and np.array_equal(A["labels"][oa], B["labels"][ob])):
            raise SystemExit(f"STOP: {cn}: the two runs were not scored on the same clips (different split files?)")
        y = A["labels"][oa]
        ca, cb = A["logits"][oa].argmax(1) == y, B["logits"][ob].argmax(1) == y
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        rs = np.random.RandomState(seed)
        idx = rs.randint(0, len(y), (n_boot, len(y)))
        ta, tb = ca[idx].mean(1), cb[idx].mean(1)
        ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        res.append(dict(condition=cn, n=int(len(y)), a=a.name, b=b.name, top1_a=float(ca.mean()), top1_b=float(cb.mean()),
                        diff=float(ca.mean() - cb.mean()), ci95_a=ci(ta), ci95_b=ci(tb), ci95_diff=ci(ta - tb),
                        only_a_right=n10, only_b_right=n01, mcnemar_exact_p=float(p), n_boot=n_boot, seed=seed))
        r = res[-1]
        print(f"{cn:16s} {a.name} {100 * r['top1_a']:.2f} [{100 * r['ci95_a'][0]:.2f}, {100 * r['ci95_a'][1]:.2f}] vs "
              f"{b.name} {100 * r['top1_b']:.2f} [{100 * r['ci95_b'][0]:.2f}, {100 * r['ci95_b'][1]:.2f}] | diff "
              f"{100 * r['diff']:+.2f} pp [{100 * r['ci95_diff'][0]:+.2f}, {100 * r['ci95_diff'][1]:+.2f}] | only A {n10}, "
              f"only B {n01}, McNemar p {p:.3g}")
    if not res:
        raise SystemExit(f"STOP: no common {part} results for {a.name} and {b.name}; evaluate both first")
    stem = f"compare_{a.name}__vs__{b.name}_{part}" + ("_dryrun" if dry else "")
    save_json(dict(results=res, env=env_info()), out / f"{stem}.json")
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print("->", out / f"{stem}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"], help="which part of each run's split file")
    ap.add_argument("--run_dirs", nargs="*", default=[])
    ap.add_argument("--dry_run", action="store_true", help="smoke test: only with --split val; *_dryrun outputs")
    ap.add_argument("--force", action="store_true", help="redo existing results (recorded in the ledger)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired McNemar + bootstrap CI of two runs")
    ap.add_argument("--limit", type=int, help="dry run only: first N clips")
    a = ap.parse_args()
    if a.dry_run and a.split != "val":
        raise SystemExit("STOP: --dry_run is for --split val only (never a test smoke run)")
    if a.limit and not a.dry_run:
        raise SystemExit("STOP: --limit is for dry runs only")
    paths = load_paths()
    if a.run_dirs:
        rows = evaluate([Path(d) for d in a.run_dirs], a.split, a.dry_run, a.force, paths, a.limit)
        write_summary(rows, a.split, a.dry_run, paths)
    if a.compare:
        compare(Path(a.compare[0]), Path(a.compare[1]), a.split, a.dry_run, paths)
    if not (a.run_dirs or a.compare):
        ap.error("give --run_dirs and/or --compare")


if __name__ == "__main__":
    main()
