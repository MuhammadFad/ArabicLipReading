"""Stratified K-fold cross-validation on official train+val (the official test set is never used).

    python -X utf8 -m src.cv --config configs/E2.yaml                       # 5 folds x 12 epochs (configs/cv.yaml)
    python -X utf8 -m src.cv --config configs/E2.yaml --group_by speaker    # StratifiedGroupKFold over speaker clusters
    python -X utf8 -m src.cv --config configs/E2.yaml --folds 2 --epochs 1 --subset 600   # smoke test

Each fold trains with a fixed reduced budget and is scored with its LAST-epoch model on the held-out fold
(selecting the best epoch on the held-out fold would bias the estimate). Per-fold metrics and mean +/- std
(sample std, ddof=1) of top-1, top-5 and macro-F1 go to runs/cv_<name>_<group>_k<K>/cv_summary.json + folds.csv.
Fold checkpoints are deleted after scoring unless --keep_checkpoints (they still checkpoint every epoch while
training, so an interrupted fold resumes with --resume).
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
    rows = []
    for f, (tr_pos, te_pos) in enumerate(splitter):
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
    summ = dict(cv=cv_name, config=cfg["_config_file"], folds=K, epochs=epochs, group_by=a.group_by, subset=a.subset,
                pool="official train+val", n_pool=int(len(pool)), per_fold=rows)
    for k in ["top1", "top5", "macro_f1"]:
        v = np.array([r[k] for r in rows])
        summ[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    save_json(summ, out_dir / "cv_summary.json")
    with open(out_dir / "folds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: summ[k] for k in ["cv", "top1", "top5", "macro_f1"]}, indent=1))


if __name__ == "__main__":
    main()
