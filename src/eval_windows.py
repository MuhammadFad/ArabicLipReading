"""Timestamp-free evaluation on VAL (Pilot C, part 2).

    python -X utf8 -m src.data.build_eval_windows        # once: builds <cache_root>/../cache_eval/
    python -X utf8 -m src.eval_windows                   # every known pilot run found under runs/pilot/
    python -X utf8 -m src.eval_windows --run_dirs runs/pilot/<run> ...

--window (all three by default):
  word_centred      the training-time input: 29 frames centred on the CSV word centre (training cache)
  fixed_centre      29 frames centred on the clip centre; CSV times not used for placement
  full_clip_centre  every 25 fps frame of the clip (29-32, mostly 30/31); batched by length, no padding
                    (the DC-TCN averages over time, so any length works without a code change)
Boundary modes (boundary models only):
  true   from the CSV word start/end (needs timestamps)
  zero   boundary input all zeros (no timestamps)
  fixed  one assumed span for every clip = mean start/end over the official train split (no timestamps)
The run's own `zero_boundary` model (Pilot B boundary_off) always sees zeros; models without a boundary input
get "none". Spatial crop: the 88x88 centre crop (same as validation during training). Uses best.pt.
Output: <runs_root>/pilot/timestamp_free/results.csv (+ results.json, predictions_<run>.npz).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.common import env_info, load_paths, save_json
from src.data.build_eval_windows import rows_file, window_dir
from src.data.dataset import CROP, MEAN, STD, load_index

KNOWN = ["E2_lrw_video_official_s1_pilotA", "E3_lrw_boundary_official_s1_pilotA",
         "E3_lrw_boundary_official_s1_pilotB_base", "E3_lrw_boundary_official_s1_pilotB_lr2",
         "E3_lrw_boundary_official_s1_pilotB_boundary_off",
         "E3_lrw_boundary_official_s1_pilotC1_dropout0.1", "E3_lrw_boundary_official_s2_pilotC2_seed2",
         "E3_lrw_boundary_official_s1_pilotC3_baug0.5",
         "E3_lrw_boundary_official_s1_pilotC4_baug_tshift3", "E3_lrw_boundary_official_s2_pilotC4_baug_tshift3"]
WINDOWS = ["word_centred", "fixed_centre", "full_clip_centre"]


def build_eval_model(cfg, paths):
    """The trained model of a run, without its init weights (best.pt is loaded by the caller)."""
    if cfg.get("architecture") == "daou_vo_mstcn":  # E_Baseline (Daou et al. VO), built by its own entry point
        from src.e_baseline import build_model as build_vo
        return build_vo(cfg).cuda()
    from src.train import build_model
    return build_model(cfg, paths, load_init=False).cuda()


def load_windows(paths, split="official", part="val"):
    d = window_dir(paths, split, part)
    rows = np.load(d / rows_file(split, part))
    fr = np.load(paths["cache_root"] / "frames.npy", mmap_mode="r")
    order = np.argsort(rows)
    wc = np.empty((len(rows),) + fr.shape[1:], np.uint8); wc[order] = fr[rows[order]]
    W = {"word_centred": (wc, None), "fixed_centre": (np.load(d / "fixed_centre_frames.npy"), None),
         "full_clip_centre": (np.load(d / "full_clip_frames.npy"), np.load(d / "full_clip_T.npy"))}
    bkey = {"word_centred": "word_centred", "fixed_centre": "fixed_centre", "full_clip_centre": "full_clip"}
    Bd = {(w, m): np.load(d / f"boundary_{bkey[w]}_{m}.npy").astype(np.float32) for w in WINDOWS for m in ("true", "fixed")}
    return rows, W, Bd, json.load(open(d / "info.json", encoding="utf-8"))


@torch.no_grad()
def run_model(model, frames, Tlen, bnd, use_b, bs=64, amp=True):
    model.eval()
    N = len(frames)
    groups = [np.arange(N)] if Tlen is None else [np.where(Tlen == t)[0] for t in np.unique(Tlen)]
    out = np.zeros((N, 100), np.float32)
    o = (96 - CROP) // 2
    for g in groups:
        T = frames.shape[1] if Tlen is None else int(Tlen[g[0]])
        for s in range(0, len(g), bs):
            ix = g[s:s + bs]
            x = torch.from_numpy(frames[ix, :T, o:o + CROP, o:o + CROP]).cuda().float().div_(255).sub_(MEAN).div_(STD)
            b = torch.from_numpy(bnd[ix, :T]).cuda() if use_b else None
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                z = model(x, b)
            out[ix] = z.float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="*")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--merge", action="store_true", help="add to the existing results.csv instead of replacing it")
    a = ap.parse_args()
    paths = load_paths()
    pr = paths["runs_root"] / "pilot"
    dirs = [Path(p) for p in a.run_dirs] if a.run_dirs else [pr / k for k in KNOWN]
    missing = [str(d) for d in dirs if not ((d / a.ckpt).exists() and (d / "config.json").exists())]
    dirs = [d for d in dirs if str(d) not in missing]
    for m in missing:
        print(f"missing (skipped): {m}  (needs {a.ckpt} + config.json)")
    rows, W, Bd, info = load_windows(paths)
    labels = np.array([int(r["label"]) for r in load_index(paths)])[rows]
    out_dir = pr / "timestamp_free"; out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    for d in dirs:
        meta = json.load(open(d / "config.json", encoding="utf-8"))
        cfg = meta["config"]
        if cfg["split"] != "official" or cfg["modality"] != "video":
            raise SystemExit(f"{d.name}: expected an official-split video model")
        model = build_eval_model(cfg, paths)
        sd = torch.load(d / a.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"])
        zb = bool(cfg.get("zero_boundary", False))
        modes = ["none"] if not cfg["use_boundary"] else (["zero (model)"] if zb else ["true", "zero", "fixed"])
        preds = {}
        for w in WINDOWS:
            frames, Tl = W[w]
            for m in modes:
                if m == "none":
                    lg = run_model(model, frames, Tl, None, False)
                else:
                    bnd = np.zeros_like(Bd[(w, "true")]) if m.startswith("zero") else Bd[(w, m)]
                    lg = run_model(model, frames, Tl, bnd, True)
                top1 = float((lg.argmax(1) == labels).mean())
                top5 = float((np.argsort(-lg, 1)[:, :5] == labels[:, None]).any(1).mean())
                res.append(dict(run=d.name, init=cfg["init"], use_boundary=cfg["use_boundary"], zero_boundary_model=zb,
                                lr=cfg["lr"], dropout=cfg["dropout"], seed=cfg["seed"], ckpt_epoch=sd.get("epoch"),
                                window=w, boundary=m, n=len(labels), top1=top1, top5=top5))
                preds[f"{w}|{m}"] = lg
                print(f"{d.name:52s} {w:17s} {m:13s} top1 {top1:.4f} top5 {top5:.4f}", flush=True)
        np.savez_compressed(out_dir / f"predictions_{d.name}.npz", labels=labels, cache_rows=rows,
                            **{k.replace("|", "__").replace(" ", "_").replace("(", "").replace(")", ""): v for k, v in preds.items()})
        del model
        torch.cuda.empty_cache()
    old = out_dir / "results.csv"
    if a.merge and old.exists():  # keep earlier runs' rows, replace the rows of runs evaluated now
        done = {r["run"] for r in res}
        prev = [dict(r) for r in csv.DictReader(open(old, newline="")) if r["run"] not in done]
        res = prev + res
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    save_json(dict(results=res, missing=missing, eval_cache_info=info, ckpt=a.ckpt, split="val", env=env_info()),
              out_dir / "results.json")
    print("->", out_dir / "results.csv")


if __name__ == "__main__":
    main()
