"""Stratified K-fold cross-validation on official train+val (the official test set is never used).

    python -X utf8 -m src.cv --config configs/E2.yaml                       # 5 folds x 12 epochs (configs/cv.yaml)
    python -X utf8 -m src.cv --config configs/E2.yaml --group_by speaker    # StratifiedGroupKFold over speaker clusters
    python -X utf8 -m src.cv --config configs/E2.yaml --folds 2 --epochs 1 --subset 600   # smoke test
    # C4-recipe CV, split over machines (folds are deterministic: same seed -> same folds everywhere):
    python -X utf8 -m src.cv --config configs/E3_c4aug_full.yaml --val_every 1 --resume --fold_ids 0,1
    python -X utf8 -m src.cv --config configs/E3_c4aug_full.yaml --summarize   # after all fold folders are in one runs/

Each fold trains with a fixed reduced budget and is scored with its LAST-epoch model on the held-out fold
(selecting the best epoch on the held-out fold would bias the estimate). Per-fold metrics and mean +/- std
(sample std, ddof=1) of top-1, top-5 and macro-F1 go to runs/cv_<name>_<group>_k<K>/cv_summary.json + folds.csv.
Fold checkpoints are deleted after scoring unless --keep_checkpoints (they still checkpoint every epoch while
training, so an interrupted fold resumes with --resume).
--fold_ids runs only some folds (default all); --summarize only aggregates finished folds (no training).
When all K folds are done: cv_summary.json + folds.csv (as before) + cv_summary.csv (per fold, mean, std) and
cv_plot.png (per-fold top-1/top-5/macro-F1 with mean +/- std, and per-fold train/held-out curves; train curves are on
mixup inputs). An estimated time is printed before training.

Options added for the C4-recipe CV (all off by default, so the commands above behave as before):
  --group_by speaker_balanced  whole speaker clusters per fold, assigned largest-first to the fold that keeps the
                               per-word counts closest to 1/K (balanced fold sizes; sklearn's StratifiedGroupKFold
                               gives 966..6,948 held-out clips with these unbalanced clusters)
  --select best                keep best.pt chosen on the fold's own held-out part (optimistic: selection and
                               scoring use the same clips) instead of the last epoch; --keep_best keeps it on disk
  --fold_span                  C27 / average-span boundary = mean word start/end of the fold's TRAINING rows
  --conditions                 score each fold in the three timestamp conditions (needs
                               src.data.build_cv_windows): with_timestamps (true boundary), avg_span, no_timestamps
                               (full clip + average span) -> <fold run>/eval_heldout_<condition>/, cv_summary.csv
                               (per fold + mean/std per condition), cv_folds_bar.png, pooled_<condition>/ (pooled
                               confusion matrix over all held-out clips)
  --subset_frac F              stratified fraction of the pool (smoke test); its summary is written even if only
                               some folds ran
Time per fold is printed and stored in fold<f>.json. A fold whose training finished (summary.json) but whose
condition scoring did not is scored on the next call without retraining.
"""
import time
import argparse
import csv
import json

import numpy as np
import yaml

from src.common import PROJECT_ROOT, load_config, load_labels, load_paths, parse_set, save_json
from src.data.dataset import split_indices, stratified_subset
from src.train import run_id_for, train_run

CONDS = [("with_timestamps", "word_centred", "true"), ("avg_span", "word_centred", "fixed"),
         ("no_timestamps", "full_clip", "fixed")]
METRICS = ["top1", "top5", "macro_precision", "macro_recall", "macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cv_config", default="configs/cv.yaml")
    ap.add_argument("--folds", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--group_by", choices=["none", "speaker", "speaker_balanced"], default="none")
    ap.add_argument("--subset", type=int, help="use only N clips of the pool (smoke test)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep_checkpoints", action="store_true")
    ap.add_argument("--val_every", type=int, help="evaluate the held-out fold every N epochs (default: only at the end)")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fold_ids", help="comma-separated fold ids to run, e.g. 0,1 (default: all folds)")
    ap.add_argument("--summarize", action="store_true", help="only aggregate finished folds; no training")
    ap.add_argument("--select", choices=["last", "best"], default="last", help="best = best.pt on the held-out fold")
    ap.add_argument("--keep_best", action="store_true", help="keep best.pt per fold (last.pt deleted when done)")
    ap.add_argument("--fold_span", action="store_true", help="boundary_aug / avg span from the fold's train rows")
    ap.add_argument("--conditions", action="store_true", help="score the three timestamp conditions per fold")
    ap.add_argument("--subset_frac", type=float, help="stratified fraction of the pool (smoke test)")
    a = ap.parse_args()
    if a.conditions and not (a.keep_best or a.keep_checkpoints):
        raise SystemExit("STOP: --conditions scores the fold checkpoint after training: add --keep_best")
    if a.select == "best" and not a.val_every:
        a.val_every = 1  # best.pt needs a held-out score every epoch
    cvc = yaml.safe_load(open(PROJECT_ROOT / a.cv_config, encoding="utf-8"))
    K = a.folds or cvc["folds"]
    epochs = a.epochs or cvc["epochs"]
    cfg = load_config(a.config, parse_set(a.set))
    paths = load_paths()
    sp, labels, speaker, _ = split_indices(paths, "official", cfg["modality"], print)
    pool = np.concatenate([sp["train"], sp["val"]])
    if a.subset:
        pool = np.random.RandomState(cfg["seed"]).choice(pool, min(a.subset, len(pool)), replace=False)
    if a.subset_frac:
        pool = stratified_subset(pool, labels, a.subset_frac, cfg["seed"])
    y = labels[pool]
    if a.conditions and not a.summarize:  # fail before training if the full-clip frames are missing or wrong
        from src.data.build_cv_windows import FullClips, cv_window_dir
        if not (cv_window_dir(paths) / "info.json").exists():
            raise SystemExit(f"STOP: {cv_window_dir(paths)} missing: run src.data.build_cv_windows on the laptop "
                             "and upload cache_eval/official_trainval")
        fc = FullClips(paths)
        if set(fc.rows.tolist()) != set(np.concatenate([sp["train"], sp["val"]]).tolist()):
            raise SystemExit("STOP: cache_eval/official_trainval rows are not exactly the official train+val rows")
        print(f"full-clip frames for the pool: {fc.info['n']:,} clips, {fc.info['extra_frames']:,} extra frames "
              f"(rebuild checked against the official val full clips: "
              f"{fc.info.get('check_official_val_rows_equal_build_eval_windows')} rows)")
        del fc
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if a.group_by == "speaker":
        groups = speaker[pool]
        assert (groups >= 0).all(), "missing speaker clusters"
        splitter = StratifiedGroupKFold(K, shuffle=True, random_state=cfg["seed"]).split(pool, y, groups)
    elif a.group_by == "speaker_balanced":
        groups = speaker[pool]
        assert (groups >= 0).all(), "missing speaker clusters"
        splitter = balanced_group_folds(y, groups, K)
    else:
        splitter = StratifiedKFold(K, shuffle=True, random_state=cfg["seed"]).split(pool, y)
    group = {"speaker": "spk", "speaker_balanced": "spkbal"}.get(a.group_by, "strat")
    cv_name = (f"cv_{cfg['name']}_{group}_k{K}" + (f"_sub{a.subset}" if a.subset else "")
               + (f"_subf{a.subset_frac:g}" if a.subset_frac else ""))
    out_dir = paths["runs_root"] / cv_name
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = list(splitter)
    if a.group_by != "none":  # no speaker cluster may be on both sides of a fold
        for f, (tr_pos, te_pos) in enumerate(splits):
            both = set(speaker[pool[tr_pos]].tolist()) & set(speaker[pool[te_pos]].tolist())
            assert not both, f"fold {f}: speaker clusters {sorted(both)} in train and held-out"
    if not a.summarize:
        print(f"pool {len(pool):,} clips (official train+val; test held out), group_by={a.group_by}")
        for f, (tr_pos, te_pos) in enumerate(splits):
            c = np.bincount(y[te_pos], minlength=100)
            print(f"  fold {f}: {len(tr_pos):,} train / {len(te_pos):,} held-out, {int((c > 0).sum())} words "
                  f"({c.min()}-{c.max()} held-out clips/word), held-out speaker clusters "
                  f"{sorted(set(speaker[pool[te_pos]].tolist()))}", flush=True)
    todo = list(range(K)) if not a.fold_ids else sorted({int(x) for x in a.fold_ids.split(",") if x.strip()})
    if any(not 0 <= f < K for f in todo):
        raise SystemExit(f"STOP: --fold_ids {todo} outside 0..{K - 1}")
    if not a.summarize:
        left = [f for f in todo if not (out_dir / f"fold{f}.json").exists()]
        sec = estimate_sec_per_epoch(cfg, len(splits[0][0]), len(splits[0][1]), a.val_every or epochs, epochs)
        print(f"{cv_name}: folds to run {left} of {K}, {epochs} epochs each, ~{len(splits[0][0])} train / "
              f"~{len(splits[0][1])} held-out clips per fold. Estimated {sec[0] * epochs / 60:.0f} min per fold, "
              f"{sec[0] * epochs * len(left) / 3600:.1f} h in total on a {sec[1]} ({sec[2]}).", flush=True)
    rows = []
    for f, (tr_pos, te_pos) in enumerate(splits):
        if a.summarize or f not in todo:
            done = out_dir / f"fold{f}.json"
            if done.exists():
                rows.append(json.load(open(done)))
            continue
        fold_cfg = dict(cfg, name=cv_name, split="official", epochs=epochs, select=a.select,
                        eval_every=a.val_every or epochs,  # held-out fold scored at the end only (saves time)
                        delete_checkpoints_when_done=not (a.keep_checkpoints or a.keep_best),
                        delete_last_when_done=a.keep_best and not a.keep_checkpoints)
        span = None
        if a.fold_span:
            span = train_span(paths, pool[tr_pos])
            if fold_cfg.get("boundary_aug"):
                fold_cfg["boundary_aug"] = dict(fold_cfg["boundary_aug"], span=list(span))
        done = out_dir / f"fold{f}.json"
        if done.exists():
            rows.append(json.load(open(done))); print(f"fold {f}: already done"); continue
        t0 = time.time()
        run_dir = paths["runs_root"] / run_id_for(fold_cfg, f"f{f}")
        if (run_dir / "summary.json").exists():  # trained earlier; only the condition scoring is missing
            s = json.load(open(run_dir / "summary.json", encoding="utf-8"))
            print(f"fold {f}: training finished earlier ({s['selected']}), scoring only", flush=True)
        else:
            s = train_run(fold_cfg, tag=f"f{f}", resume=a.resume, train_idx=pool[tr_pos], val_idx=pool[te_pos],
                          eval_sets={"heldout": pool[te_pos]}, paths=paths)
        r = s["results"]["heldout"]
        row = dict(fold=f, run_id=s["run_id"], n_train=int(len(tr_pos)), n_heldout=int(len(te_pos)),
                   top1=r["top1"], top5=r["top5"], macro_f1=r["macro_f1"], epoch=r["ckpt_epoch"],
                   n_speakers_heldout=int(len(np.unique(speaker[pool[te_pos]]))), selected=s["selected"])
        if span is not None:
            row["fold_span"] = list(span)
        if a.conditions:
            if span is None:
                b = fold_cfg.get("boundary_aug") or {}
                span = tuple(b["span"]) if b.get("span") else train_span(paths, pool[tr_pos])
            row["conditions"] = eval_conditions(run_dir, fold_cfg, pool[te_pos], span, paths, s["selected"])
        row["fold_sec"] = round(time.time() - t0, 1)
        save_json(row, done)
        print(f"fold {f} done in {row['fold_sec'] / 60:.1f} min: held-out top-1 {row['top1']:.4f}"
              + ("".join(f", {c} {m['top1']:.4f}" for c, m in row.get("conditions", {}).items())), flush=True)
        rows.append(row)
    if len(rows) < K and not (a.subset or a.subset_frac and rows):
        print(f"{len(rows)}/{K} folds finished ({[r['fold'] for r in rows]}); summary written when all {K} are in "
              f"{out_dir} (copy the other machine's fold*.json and fold run folders there, then --summarize).")
        return
    if not rows:
        print("no finished folds"); return
    rows.sort(key=lambda r: r["fold"])
    summ = dict(cv=cv_name, config=cfg["_config_file"], folds=K, epochs=epochs, group_by=a.group_by, subset=a.subset,
                subset_frac=a.subset_frac, folds_done=len(rows), select=a.select,
                pool="official train+val", n_pool=int(len(pool)), per_fold=rows)
    for k in ["top1", "top5", "macro_f1"]:
        v = np.array([r[k] for r in rows])
        summ[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    save_json(summ, out_dir / "cv_summary.json")
    with open(out_dir / "folds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if all("conditions" in r for r in rows):
        summ["conditions"] = summarize_conditions(out_dir, rows, summ, paths)
        save_json(summ, out_dir / "cv_summary.json")
        plot_cv(out_dir, rows, summ, paths)
        print(json.dumps({c: {k: v for k, v in d.items() if k in ("top1", "macro_f1")}
                          for c, d in summ["conditions"].items()}, indent=1))
        return
    with open(out_dir / "cv_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["fold", "n_train", "n_heldout", "epoch", "top1", "top5", "macro_f1"])
        for r in rows:
            w.writerow([r["fold"], r["n_train"], r["n_heldout"], r["epoch"], r["top1"], r["top5"], r["macro_f1"]])
        for stat in ("mean", "std"):
            w.writerow([stat, "", "", ""] + [summ[k][stat] for k in ("top1", "top5", "macro_f1")])
    plot_cv(out_dir, rows, summ, paths)
    print(json.dumps({k: summ[k] for k in ["cv", "top1", "top5", "macro_f1"]}, indent=1))


def balanced_group_folds(y, groups, K):
    """Whole groups per fold: largest group first, into the fold whose per-word counts stay closest to 1/K of the
    pool (sum of squared deviations). Deterministic. Returns [(train_pos, heldout_pos)] like sklearn splitters."""
    n_cls = int(y.max()) + 1
    target = np.bincount(y, minlength=n_cls) / K
    fold_counts = np.zeros((K, n_cls))
    assign = {}
    G = np.unique(groups)
    for g in sorted(G, key=lambda g: (-int((groups == g).sum()), int(g))):
        cg = np.bincount(y[groups == g], minlength=n_cls)
        cost = [((fold_counts[f] + cg - target) ** 2).sum() - ((fold_counts[f] - target) ** 2).sum() for f in range(K)]
        f = int(np.argmin(cost)); fold_counts[f] += cg; assign[int(g)] = f
    fold_of = np.array([assign[int(g)] for g in groups])
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(K)]


def train_span(paths, rows):
    """Mean word start / end (s) over the given cache rows (a fold's TRAINING rows)."""
    with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as fh:
        idx = list(csv.DictReader(fh))
    return (float(np.mean([float(idx[r]["start"]) for r in rows])), float(np.mean([float(idx[r]["end"]) for r in rows])))


def eval_conditions(run_dir, cfg, held, span, paths, ck_name):
    """Score the selected checkpoint on the held-out rows in the three timestamp conditions."""
    import torch
    from src.data.build_cv_windows import FullClips
    from src.data.build_eval_windows import boundary
    from src.data.windowing import T_WIN
    from src.eval_windows import build_eval_model, run_model
    from src.evaluate import compute_metrics, write_outputs
    names = load_labels(paths)
    with open(paths["cache_root"] / "index.csv", encoding="utf-8-sig") as fh:
        idx = list(csv.DictReader(fh))
    held = np.asarray(held, np.int64)
    labels = np.array([int(idx[r]["label"]) for r in held])
    order = np.argsort(held)
    fr = np.load(paths["cache_root"] / "frames.npy", mmap_mode="r")
    wc = np.empty((len(held),) + fr.shape[1:], np.uint8); wc[order] = fr[held[order]]
    full, T = FullClips(paths).get(held)
    B = {("word_centred", "true"): np.load(paths["cache_root"] / "boundary.npy")[held].astype(np.float32),
         ("word_centred", "fixed"): np.stack([boundary(int(idx[r]["k0"]) + np.arange(T_WIN), *span)
                                              for r in held]).astype(np.float32),
         ("full_clip", "fixed"): np.zeros(full.shape[:2], np.float32)}
    for i, t in enumerate(T):
        B[("full_clip", "fixed")][i, :t] = boundary(np.arange(t), *span)
    sd = torch.load(run_dir / ck_name, map_location="cpu", weights_only=False)
    model = build_eval_model(cfg, paths); model.load_state_dict(sd["model"])
    out = {}
    for cn, w, bm in CONDS:
        if not cfg["use_boundary"] and cn == "avg_span":
            continue
        frames, Tl = (wc, None) if w == "word_centred" else (full, T)
        use_b = bool(cfg["use_boundary"])
        lg = run_model(model, frames, Tl, B[(w, bm)] if use_b else None, use_b)
        m, extra = compute_metrics(lg, labels, names)
        m.update(run_id=run_dir.name, condition=cn, window=w, boundary=bm if use_b else "none", ckpt=ck_name,
                 ckpt_epoch=sd.get("epoch"), assumed_span=list(span))
        write_outputs(run_dir / f"eval_heldout_{cn}", m, extra, names, lg, labels, held)
        out[cn] = {k: m[k] for k in ["n"] + METRICS}
        print(f"  {run_dir.name} {cn:16s} top1 {m['top1']:.4f} top5 {m['top5']:.4f} macroF1 {m['macro_f1']:.4f}",
              flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def summarize_conditions(out_dir, rows, summ, paths):
    """cv_summary.csv (per fold x condition, then mean / std per condition), pooled confusion matrices, bar chart."""
    from src.evaluate import compute_metrics, write_outputs
    names = load_labels(paths)
    conds = [c for c, _, _ in CONDS if all(c in r["conditions"] for r in rows)]
    res = {}
    with open(out_dir / "cv_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "condition", "n_train", "n_heldout", "epoch", "selected", *METRICS])
        for c in conds:
            for r in rows:
                w.writerow([r["fold"], c, r["n_train"], r["n_heldout"], r["epoch"], r.get("selected", "")]
                           + [r["conditions"][c][k] for k in METRICS])
        for c in conds:
            res[c] = {}
            for k in METRICS:
                v = np.array([r["conditions"][c][k] for r in rows])
                res[c][k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
            for stat in ("mean", "std"):
                w.writerow([stat, c, "", "", "", ""] + [res[c][k][stat] for k in METRICS])
    for c in conds:  # pooled over folds: every pool clip is held out exactly once
        L, Y, I = [], [], []
        for r in rows:
            z = np.load(paths["runs_root"] / r["run_id"] / f"eval_heldout_{c}" / "predictions.npz")
            L.append(z["logits"]); Y.append(z["labels"]); I.append(z["idx"])
        lg, yy, ii = np.concatenate(L), np.concatenate(Y), np.concatenate(I)
        m, extra = compute_metrics(lg, yy, names)
        m.update(condition=c, pooled_over_folds=[r["fold"] for r in rows])
        write_outputs(out_dir / f"pooled_{c}", m, extra, names, lg, yy, ii)
        res[c]["pooled"] = {k: m[k] for k in ["n"] + METRICS}
    plot_folds_bar(out_dir, rows, conds, res, summ)
    return res


def plot_folds_bar(out_dir, rows, conds, res, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    label = {"with_timestamps": "true boundary", "avg_span": "average span", "no_timestamps": "full clip + avg span"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, k, name in [(axes[0], "top1", "top-1"), (axes[1], "macro_f1", "macro-F1")]:
        wdt = 0.8 / len(conds)
        for j, c in enumerate(conds):
            x = np.arange(len(rows)) + (j - (len(conds) - 1) / 2) * wdt
            v = [100 * r["conditions"][c][k] for r in rows]
            mu, sd = 100 * res[c][k]["mean"], 100 * res[c][k]["std"]
            ax.bar(x, v, width=wdt * 0.95, label=f"{label[c]}: {mu:.2f} ± {sd:.2f}")
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"fold {r['fold']}\n(n={r['n_heldout']})" for r in rows])
        lo = min(100 * r["conditions"][c][k] for r in rows for c in conds)
        ax.set_ylim(max(0, lo - 5), 100); ax.set_ylabel(f"held-out {name} (%)"); ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(conds),
                  title="condition: mean ± std over folds", title_fontsize=8, frameon=False)
    fig.suptitle(f"{summ['cv']}: fold by fold ({summ['select']} checkpoint)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / "cv_folds_bar.png", dpi=130); plt.close(fig)


# Measured seconds per (train clip x epoch) for the E3-size video model: Colab T4 from E3_c4aug_full
# (91.4 min of epochs / 30 epochs / 14,949 clips, incl. val); laptop RTX 4060 from Pilot C (~70 s / 2,990 clips).
SEC_PER_CLIP_EPOCH = {"T4": 0.01223, "4060": 0.0234}


def estimate_sec_per_epoch(cfg, n_train, n_held, val_every, epochs):
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    key = next((k for k in SEC_PER_CLIP_EPOCH if k in gpu), None)
    rate = SEC_PER_CLIP_EPOCH.get(key, SEC_PER_CLIP_EPOCH["T4"])
    if cfg["modality"] != "video":
        return rate * 0.5 * n_train, gpu, "audio: rough guess (half the video rate)"
    # held-out evaluation costs about a third of a training pass per clip
    sec = rate * n_train + (rate / 3) * n_held / max(1, val_every) * (1 if val_every < epochs else 1 / epochs)
    note = "measured on this GPU type" if key else "no measurement for this GPU: T4 rate used"
    return sec, gpu, note


def plot_cv(out_dir, rows, summ, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.6))
    ks = ["top1", "top5", "macro_f1"]
    for i, k in enumerate(ks):
        v = [100 * r[k] for r in rows]
        a0.bar([i + (j - (len(v) - 1) / 2) * 0.15 for j in range(len(v))], v, width=0.14, color="#4c72b0", alpha=.75)
        a0.errorbar(i, 100 * summ[k]["mean"], yerr=100 * summ[k]["std"], fmt="D", color="k", capsize=6)
        a0.text(i, 100 * summ[k]["mean"] + 100 * summ[k]["std"] + 0.4,
                f"{100 * summ[k]['mean']:.2f} ± {100 * summ[k]['std']:.2f}", ha="center", fontsize=8)
    lo = min(100 * r[k] for r in rows for k in ks)
    a0.set_xticks(range(3)); a0.set_xticklabels(["top-1", "top-5", "macro-F1"]); a0.set_ylim(max(0, lo - 3), 100.5)
    a0.set_ylabel("held-out fold (%)"); a0.set_title(f"{summ['cv']}\nbars = folds, diamond = mean ± std", fontsize=10)
    a0.grid(axis="y", alpha=.3)
    for r in rows:
        log = paths["runs_root"] / r["run_id"] / "train_log.csv"
        if not log.exists():
            continue
        L = list(csv.DictReader(open(log)))
        ep = [int(x["epoch"]) for x in L]
        line, = a1.plot(ep, [100 * float(x["train_top1"]) for x in L], "--", lw=1)
        hv = [(e, 100 * float(x["val_top1"])) for e, x in zip(ep, L) if x["val_top1"] not in ("", "nan")]
        a1.plot(*zip(*hv), "-o", ms=3, color=line.get_color(), label=f"fold {r['fold']}")
    a1.set_xlabel("epoch"); a1.set_ylabel("top-1 (%)"); a1.grid(alpha=.3); a1.legend(fontsize=8)
    a1.set_title("per fold: solid = held-out fold, dashed = train\n(train top-1 is measured on mixup inputs)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / "cv_plot.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
