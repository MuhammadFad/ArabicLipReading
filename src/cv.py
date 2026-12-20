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
"""
import argparse
import csv
import json

import numpy as np
import yaml

from src.common import PROJECT_ROOT, load_config, load_paths, parse_set, save_json
from src.data.dataset import split_indices
from src.train import train_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cv_config", default="configs/cv.yaml")
    ap.add_argument("--folds", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--group_by", choices=["none", "speaker"], default="none")
    ap.add_argument("--subset", type=int, help="use only N clips of the pool (smoke test)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep_checkpoints", action="store_true")
    ap.add_argument("--val_every", type=int, help="evaluate the held-out fold every N epochs (default: only at the end)")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fold_ids", help="comma-separated fold ids to run, e.g. 0,1 (default: all folds)")
    ap.add_argument("--summarize", action="store_true", help="only aggregate finished folds; no training")
    a = ap.parse_args()
    cvc = yaml.safe_load(open(PROJECT_ROOT / a.cv_config, encoding="utf-8"))
    K = a.folds or cvc["folds"]
    epochs = a.epochs or cvc["epochs"]
    cfg = load_config(a.config, parse_set(a.set))
    paths = load_paths()
    sp, labels, speaker, _ = split_indices(paths, "official", cfg["modality"], print)
    pool = np.concatenate([sp["train"], sp["val"]])
    if a.subset:
        pool = np.random.RandomState(cfg["seed"]).choice(pool, min(a.subset, len(pool)), replace=False)
    y = labels[pool]
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if a.group_by == "speaker":
        groups = speaker[pool]
        assert (groups >= 0).all(), "missing speaker clusters"
        splitter = StratifiedGroupKFold(K, shuffle=True, random_state=cfg["seed"]).split(pool, y, groups)
    else:
        splitter = StratifiedKFold(K, shuffle=True, random_state=cfg["seed"]).split(pool, y)
    group = "spk" if a.group_by == "speaker" else "strat"
    cv_name = f"cv_{cfg['name']}_{group}_k{K}" + (f"_sub{a.subset}" if a.subset else "")
    out_dir = paths["runs_root"] / cv_name
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = list(splitter)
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
        fold_cfg = dict(cfg, name=cv_name, split="official", epochs=epochs, select="last",
                        eval_every=a.val_every or epochs,  # held-out fold scored at the end only (saves time)
                        delete_checkpoints_when_done=not a.keep_checkpoints)
        done = out_dir / f"fold{f}.json"
        if done.exists():
            rows.append(json.load(open(done))); print(f"fold {f}: already done"); continue
        s = train_run(fold_cfg, tag=f"f{f}", resume=a.resume, train_idx=pool[tr_pos], val_idx=pool[te_pos],
                      eval_sets={"heldout": pool[te_pos]}, paths=paths)
        r = s["results"]["heldout"]
        row = dict(fold=f, run_id=s["run_id"], n_train=int(len(tr_pos)), n_heldout=int(len(te_pos)),
                   top1=r["top1"], top5=r["top5"], macro_f1=r["macro_f1"], epoch=r["ckpt_epoch"],
                   n_speakers_heldout=int(len(np.unique(speaker[pool[te_pos]]))))
        save_json(row, done)
        rows.append(row)
    if len(rows) < K:
        print(f"{len(rows)}/{K} folds finished ({[r['fold'] for r in rows]}); summary written when all {K} are in "
              f"{out_dir} (copy the other machine's fold*.json and fold run folders there, then --summarize).")
        return
    rows.sort(key=lambda r: r["fold"])
    summ = dict(cv=cv_name, config=cfg["_config_file"], folds=K, epochs=epochs, group_by=a.group_by, subset=a.subset,
                pool="official train+val", n_pool=int(len(pool)), per_fold=rows)
    for k in ["top1", "top5", "macro_f1"]:
        v = np.array([r[k] for r in rows])
        summ[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    save_json(summ, out_dir / "cv_summary.json")
    with open(out_dir / "folds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(out_dir / "cv_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["fold", "n_train", "n_heldout", "epoch", "top1", "top5", "macro_f1"])
        for r in rows:
            w.writerow([r["fold"], r["n_train"], r["n_heldout"], r["epoch"], r["top1"], r["top5"], r["macro_f1"]])
        for stat in ("mean", "std"):
            w.writerow([stat, "", "", ""] + [summ[k][stat] for k in ("top1", "top5", "macro_f1")])
    plot_cv(out_dir, rows, summ, paths)
    print(json.dumps({k: summ[k] for k in ["cv", "top1", "top5", "macro_f1"]}, indent=1))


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
