"""E4: fine-tune the audio teacher on the TRAIN split only, then save its logits for every training clip.

    python -X utf8 -m src.teacher --config configs/E4.yaml --split official
    python -X utf8 -m src.teacher --config configs/E4.yaml --split official --crossfit

Default: one teacher trained on all training clips; logits of the same clips -> runs/<E4 run>/teacher_logits.npy.
--crossfit: the training clips are split into two label-stratified halves; teacher A trains on half 0 and
teacher B on half 1 (same budget/val set). Each clip's soft target comes from the teacher that did NOT see it.
Output: runs/<name>_<split>_s<seed>_crossfit/teacher_logits.npy.

teacher_logits.npy: float32 [N_cache, 100], indexed by cache row; NaN rows = no teacher target
(non-training clips, or clips without audio), which switches the distillation term off for them.
Use the cross-fitted file in E5 with:
  --set distill.teacher_logits="{runs_root}/E4_audio_teacher_{split}_s{teacher_seed}_crossfit/teacher_logits.npy"
"""
import argparse
import json

import numpy as np
import torch

from src.common import load_config, load_paths, parse_set, save_json
from src.data.dataset import LRWARDataset, load_index, make_loader, split_indices
from src.evaluate import predict
from src.train import build_model, run_id_for, train_run


def logits_for(run_dir, cfg, paths, idx, labels):
    model = build_model(cfg, paths, load_init=False).cuda()
    sd = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    ds = LRWARDataset(paths, idx, labels, cfg["modality"], False, cfg["use_boundary"], False)
    dl = make_loader(ds, 128, False, num_workers=min(4, cfg["num_workers"]), persistent_workers=False)
    lg, y, ii = predict(model, dl, amp=cfg.get("amp", True))
    return lg, y, ii, sd.get("epoch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/E4.yaml")
    ap.add_argument("--split", choices=["official", "speaker"])
    ap.add_argument("--crossfit", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--subset", type=int)
    ap.add_argument("--tag")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = parse_set(a.set)
    if a.split:
        over["split"] = a.split
    if a.epochs:
        over["epochs"] = a.epochs
    cfg = load_config(a.config, over)
    paths = load_paths()
    assert cfg["modality"] == "audio", "teacher must be an audio config"
    sp, labels, _, _ = split_indices(paths, cfg["split"], "audio", print)
    n_cache = len(load_index(paths))
    train_all = sp["train"]
    if a.subset:
        train_all = np.random.RandomState(cfg["seed"]).choice(train_all, min(a.subset, len(train_all)), replace=False)
    out = np.full((n_cache, cfg.get("num_classes", 100)), np.nan, np.float32)
    info = dict(split=cfg["split"], crossfit=a.crossfit, n_train=int(len(train_all)))

    if not a.crossfit:
        s = train_run(cfg, tag=a.tag, resume=a.resume, overwrite=a.overwrite, train_idx=train_all, paths=paths)
        rdir = paths["runs_root"] / s["run_id"]
        lg, y, ii, ep = logits_for(rdir, cfg, paths, train_all, labels)
        out[ii] = lg
        info.update(teacher_run=s["run_id"], teacher_epoch=ep, teacher_train_top1=float((lg.argmax(1) == y).mean()),
                    teacher_val_top1=s["best_val_top1"])
    else:
        from sklearn.model_selection import StratifiedKFold
        halves = list(StratifiedKFold(2, shuffle=True, random_state=cfg["seed"]).split(train_all, labels[train_all]))
        rdir = paths["runs_root"] / (run_id_for(cfg, a.tag) + "_crossfit")
        info["teachers"] = []
        for h, (tr_pos, ho_pos) in enumerate(halves):
            tag = "_".join(t for t in [a.tag, f"cf{h}"] if t)
            s = train_run(cfg, tag=tag, resume=a.resume, overwrite=a.overwrite, train_idx=train_all[tr_pos], paths=paths)
            tdir = paths["runs_root"] / s["run_id"]
            held = train_all[ho_pos]  # clips this teacher never saw
            lg, y, ii, ep = logits_for(tdir, cfg, paths, held, labels)
            out[ii] = lg
            info["teachers"].append(dict(run=s["run_id"], trained_on=int(len(tr_pos)), predicts=int(len(held)),
                                         epoch=ep, heldout_top1=float((lg.argmax(1) == y).mean()),
                                         val_top1=s["best_val_top1"]))
    rdir.mkdir(parents=True, exist_ok=True)
    np.save(rdir / "teacher_logits.npy", out)
    info.update(file=str(rdir / "teacher_logits.npy"), rows_with_targets=int(np.isfinite(out).all(1).sum()))
    save_json(info, rdir / "teacher_logits_info.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
