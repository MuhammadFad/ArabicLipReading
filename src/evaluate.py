"""Evaluate a checkpoint on a split.

    python -X utf8 -m src.evaluate --run_dir runs/E2_official_s1 --split test [--ckpt best.pt]
    python -X utf8 -m src.evaluate --run_dir runs/pilot/<run> --split val --tta flip_crops5

--tta (video only): none = the 88x88 centre crop (same as training-time validation); flip = centre + its
horizontal flip; crops5 = 4 corner + centre 88x88 crops of the 96x96 frames; flip_crops5 = those 5 + their flips.
Softmax probabilities are averaged over the views; the stored "logits" are log(mean prob).

Writes <run_dir>/eval_<split>_<ckpt>/: metrics.json (top-1, top-5, macro P/R/F1, sklearn classification
report), confusion_matrix.csv/.png, per_word_accuracy.csv, confused_pairs.csv (20 most confused pairs),
classification_report.txt, predictions.npz (logits, labels, cache row ids).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.common import load_labels, load_paths, save_json


@torch.no_grad()
def predict(model, loader, device="cuda", amp=True):
    model.eval()
    L, Y, I = [], [], []
    for x, y, idx, b in loader:
        x = x.to(device, non_blocking=True)
        b = b.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            z = model(x, b if model.use_boundary else None)
        L.append(z.float().cpu()); Y.append(y); I.append(idx)
    return torch.cat(L).numpy(), torch.cat(Y).numpy(), torch.cat(I).numpy()


CROP, FULL = 88, 96
TTA_MODES = ("none", "flip", "crops5", "flip_crops5")


def tta_views(x, mode):
    """x: (B, T, 96, 96) normalised frames -> list of (B, T, 88, 88) views."""
    o, m = (FULL - CROP) // 2, FULL - CROP
    offs = [(o, o)] if mode in ("none", "flip") else [(o, o), (0, 0), (0, m), (m, 0), (m, m)]
    views = [x[..., dy:dy + CROP, dx:dx + CROP] for dy, dx in offs]
    if mode in ("flip", "flip_crops5"):
        views += [v.flip(-1) for v in views]
    return views


@torch.no_grad()
def predict_tta(model, loader, mode="none", device="cuda", amp=True):
    """Like predict(), but the loader must give 96x96 frames (LRWARDataset(eval_crop="full"))."""
    model.eval()
    L, Y, I = [], [], []
    for x, y, idx, b in loader:
        x = x.to(device, non_blocking=True); b = b.to(device, non_blocking=True)
        p = 0
        views = tta_views(x, mode)
        for v in views:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                z = model(v.contiguous(), b if model.use_boundary else None)
            p = p + torch.softmax(z.float(), -1)
        L.append(torch.log(p / len(views)).cpu()); Y.append(y); I.append(idx)
    return torch.cat(L).numpy(), torch.cat(Y).numpy(), torch.cat(I).numpy()


def topk(logits, labels, k):
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == labels[:, None]).any(1).mean())


def compute_metrics(logits, labels, class_names, full=True):
    import warnings
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
    warnings.filterwarnings("ignore", module="sklearn")  # tiny smoke subsets trigger "few samples per class" notes
    pred = logits.argmax(1)
    n = len(class_names)
    m = dict(n=int(len(labels)), top1=float((pred == labels).mean()), top5=topk(logits, labels, 5))
    p, r, f, _ = precision_recall_fscore_support(labels, pred, labels=range(n), average="macro", zero_division=0)
    m.update(macro_precision=float(p), macro_recall=float(r), macro_f1=float(f))
    if not full:
        return m, None
    cm = confusion_matrix(labels, pred, labels=range(n))
    rep = classification_report(labels, pred, labels=range(n), target_names=class_names, zero_division=0,
                                output_dict=True, digits=4)
    rep_txt = classification_report(labels, pred, labels=range(n), target_names=class_names, zero_division=0, digits=4)
    support = cm.sum(1)
    per_word = [dict(label=i, word=class_names[i], support=int(support[i]),
                     accuracy=float(cm[i, i] / support[i]) if support[i] else None) for i in range(n)]
    off = cm.copy(); np.fill_diagonal(off, 0)
    sym = off + off.T
    iu = np.triu_indices(n, 1)
    order = np.argsort(-sym[iu])[:20]
    pairs = [dict(word_a=class_names[iu[0][o]], word_b=class_names[iu[1][o]], a_as_b=int(off[iu[0][o], iu[1][o]]),
                  b_as_a=int(off[iu[1][o], iu[0][o]]), total=int(sym[iu][o])) for o in order if sym[iu][o] > 0]
    m["classification_report"] = rep
    return m, dict(cm=cm, per_word=per_word, pairs=pairs, report_txt=rep_txt)


def write_outputs(out_dir, metrics, extra, class_names, logits=None, labels=None, idx=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out / "metrics.json")
    if extra is None:
        return
    cm = extra["cm"]
    with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["true\\pred"] + class_names)
        for i, row in enumerate(cm):
            w.writerow([class_names[i]] + row.tolist())
    with open(out / "per_word_accuracy.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["label", "word", "support", "accuracy"]); w.writeheader(); w.writerows(extra["per_word"])
    with open(out / "confused_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["word_a", "word_b", "a_as_b", "b_as_a", "total"]); w.writeheader(); w.writerows(extra["pairs"])
    (out / "classification_report.txt").write_text(extra["report_txt"], encoding="utf-8")
    if logits is not None:
        np.savez_compressed(out / "predictions.npz", logits=logits.astype(np.float32), labels=labels, idx=idx)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cmn, cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("predicted class index (see confusion_matrix.csv for words)"); ax.set_ylabel("true class index")
    ax.set_title(f"Confusion matrix (row-normalised)  top-1={metrics['top1']:.4f}  n={metrics['n']}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=130); plt.close(fig)


def evaluate_run(run_dir, split="test", ckpt="best.pt", batch_size=64, num_workers=4, paths=None, indices=None,
                 tag=None, tta=None):
    """tta=None: plain centre crop, output eval_<split>_<ckpt>/; tta="none"/"flip"/...: output ..._tta-<mode>/."""
    from src.data.dataset import LRWARDataset, make_loader, split_indices
    from src.train import build_model
    run_dir = Path(run_dir)
    paths = paths or load_paths()
    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))["config"]
    names = load_labels(paths)
    sp, labels, _, _ = split_indices(paths, cfg["split"], cfg["modality"])
    idx = sp[split] if indices is None else indices
    use_tta = tta not in (None, "none")
    if use_tta and cfg["modality"] != "video":
        raise SystemExit("--tta is for video models only")
    ds = LRWARDataset(paths, idx, labels, cfg["modality"], train=False, use_boundary=cfg["use_boundary"],
                      eval_crop="full" if use_tta else "center")
    dl = make_loader(ds, batch_size, False, num_workers=num_workers, persistent_workers=False)
    model = build_model(cfg, paths, load_init=False).cuda()
    sd = torch.load(run_dir / ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    if use_tta:
        logits, y, ids = predict_tta(model, dl, tta, amp=cfg.get("amp", True))
    else:
        logits, y, ids = predict(model, dl, amp=cfg.get("amp", True))
    ds.close()
    m, extra = compute_metrics(logits, y, names)
    m.update(run_dir=str(run_dir), split=split, ckpt=ckpt, ckpt_epoch=sd.get("epoch"), split_type=cfg["split"], tta=tta or "none")
    out = run_dir / (f"eval_{tag or split}_{Path(ckpt).stem}" + (f"_tta-{tta}" if tta else ""))
    write_outputs(out, m, extra, names, logits, y, ids)
    return m, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--tta", choices=TTA_MODES, help="default: no TTA (plain centre crop)")
    a = ap.parse_args()
    m, out = evaluate_run(a.run_dir, a.split, a.ckpt, a.batch_size, a.num_workers, tta=a.tta)
    print(json.dumps({k: v for k, v in m.items() if k != "classification_report"}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
