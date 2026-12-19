"""Train a lip-reading (or audio teacher) model.

    python -X utf8 -m src.train --config configs/E2.yaml --split official          # full run
    python -X utf8 -m src.train --config configs/E2.yaml --split official --resume # continue from last.pt
    python -X utf8 -m src.train --config configs/E2.yaml --smoke_n 1000 --epochs 1 --tag smoke
    python -X utf8 -m src.train --config configs/E2.yaml --subset 0.2 --epochs 10 --runs_subdir pilot --eval_sets val
    python -X utf8 -m src.train --config configs/E2.yaml --benchmark               # Phase-0 speed benchmark

Every run writes runs/<run_id>/: config.json (resolved config, seed, env versions, data counts), train_log.csv,
tb/ (TensorBoard), last.pt (every epoch; full state for --resume), best.pt (best val top-1), and at the end
eval_<set>_<ckpt>/ for each evaluation set (metrics.json, confusion matrix, per-word accuracy, ...).
AdamW/SGD + linear warmup + cosine (per optimizer step), AMP (autocast fp16 + GradScaler), channels_last,
gradient clipping, gradient accumulation, mixup, optional distillation. Fixed epoch budget, no early stopping.
"""
import argparse
import csv
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from src.common import env_info, load_config, load_labels, load_paths, parse_set, save_json, set_seed
from src.data.dataset import LRWARDataset, load_index, make_loader, mixup_batch, split_indices, stratified_subset
from src.evaluate import compute_metrics, predict, write_outputs
from src.losses import ce, distill


# ----------------------------------------------------------------------------- builders
def build_model(cfg, paths, load_init=True):
    from src.models.audio import audio_model
    from src.models.visual import visual_model
    init = cfg["init"] if load_init else "random"
    if cfg["modality"] == "video":
        m = visual_model(init, cfg["use_boundary"], cfg.get("num_classes", 100), cfg["dropout"], paths)
        if cfg.get("channels_last", False):  # code default off; base.yaml sets it
            m.net.trunk.to(memory_format=torch.channels_last)
        m.zero_boundary = bool(cfg.get("zero_boundary", False))
    else:
        m = audio_model(init, cfg["use_boundary"], cfg.get("num_classes", 100), cfg["dropout"], paths)
    return m


def build_optimizer(cfg, model):
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                 fused=cfg.get("fused_optimizer", True))  # fused: ~25% faster step, same maths
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg.get("momentum", 0.9),
                               weight_decay=cfg.get("sgd_weight_decay", 1e-4))
    raise ValueError(cfg["optimizer"])


def build_scheduler(cfg, opt, steps_per_epoch):
    total = max(1, cfg["epochs"] * steps_per_epoch)
    warm = int(round(cfg.get("warmup_epochs", 1) * steps_per_epoch))
    floor = cfg.get("min_lr_ratio", 0.01)

    def f(s):
        if s < warm:
            return (s + 1) / warm
        p = (s - warm) / max(1, total - warm)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def run_id_for(cfg, tag=None):
    return f"{cfg['name']}_{cfg['split']}_s{cfg['seed']}" + (f"_{tag}" if tag else "")


def teacher_path(cfg, paths):
    d = cfg["distill"]
    return Path(str(d["teacher_logits"]).format(runs_root=paths["runs_root"], split=cfg["split"],
                                                 teacher_seed=d.get("teacher_seed", 1)))


def _save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), numpy=np.random.get_state(),
                python=random.getstate())


def _set_rng(s):
    torch.set_rng_state(s["torch"]); torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"]); random.setstate(s["python"])


# ----------------------------------------------------------------------------- one epoch
def train_epoch(model, loader, opt, sched, scaler, cfg, teacher=None, teacher_mask=None, gen=None, max_steps=None,
                sync_timing=False):
    model.train()
    accum = cfg.get("grad_accum", 1)
    amp = cfg.get("amp", True)
    ls = cfg.get("label_smoothing", 0.0)
    dcfg = cfg.get("distill")
    tot_loss = tot_correct = tot_n = 0.0
    data_t = comp_t = 0.0
    step = 0
    opt.zero_grad(set_to_none=True)
    t_end = time.perf_counter()
    for it, (x, y, idx, b) in enumerate(loader):
        t_data = time.perf_counter()
        data_t += t_data - t_end
        x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True); b = b.cuda(non_blocking=True)
        t = teacher[idx.cuda(non_blocking=True)] if teacher is not None else None
        xm, (ya, yb), bm, (ta, tb), lam = mixup_batch(x, y, b, t, cfg.get("mixup_alpha", 0.0), gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            z = model(xm, bm if cfg["use_boundary"] else None)
        if teacher is not None:
            # rows without teacher logits are NaN -> KD weight 0 for them (plain CE)
            mask_a, mask_b = torch.isfinite(ta).all(1).float(), torch.isfinite(tb).all(1).float()
            loss = lam * distill(z, torch.nan_to_num(ta), ya, dcfg["alpha"], dcfg["T"], ls, mask_a) + \
                (1 - lam) * distill(z, torch.nan_to_num(tb), yb, dcfg["alpha"], dcfg["T"], ls, mask_b)
        else:
            loss = lam * ce(z, ya, ls) + (1 - lam) * ce(z, yb, ls)
        scaler.scale(loss / accum).backward()
        if (it + 1) % accum == 0:
            if cfg.get("grad_clip", 0) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            if sched is not None:
                sched.step()
            step += 1
        with torch.no_grad():
            pred = z.argmax(1)
            corr = lam * (pred == ya).float().sum() + (1 - lam) * (pred == yb).float().sum()
        if sync_timing:
            torch.cuda.synchronize()
        n = x.size(0)
        tot_loss += float(loss.item()) * n  # .item() synchronises, so compute time below is real GPU time
        tot_correct += float(corr.item()); tot_n += n
        t_end = time.perf_counter()
        comp_t += t_end - t_data
        if max_steps and step >= max_steps:
            break
    return dict(loss=tot_loss / max(tot_n, 1), top1=tot_correct / max(tot_n, 1), data_sec=data_t, compute_sec=comp_t,
                steps=step, samples=int(tot_n))


@torch.no_grad()
def eval_logits(model, loader, cfg):
    logits, y, idx = predict(model, loader, amp=cfg.get("amp", True))
    loss = float(ce(torch.from_numpy(logits), torch.from_numpy(y)).item())
    return logits, y, idx, loss


# ----------------------------------------------------------------------------- full run
def train_run(cfg, tag=None, resume=False, overwrite=False, train_idx=None, val_idx=None, eval_sets=None,
              smoke_n=None, paths=None, dummy_teacher=False, log=print):
    paths = paths or load_paths()
    rid = run_id_for(cfg, tag)
    run_dir = paths["runs_root"] / cfg.get("runs_subdir", "") / rid
    if (run_dir / "last.pt").exists() and not (resume or overwrite):
        raise SystemExit(f"{run_dir} already has last.pt: pass --resume to continue or --overwrite to restart")
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"], cfg.get("deterministic", False), cfg.get("cudnn_benchmark", False))
    names = load_labels(paths)

    sp, labels, speaker, sinfo = split_indices(paths, cfg["split"], cfg["modality"], log)
    tr = sp["train"] if train_idx is None else np.asarray(train_idx)
    va = sp["val"] if val_idx is None else np.asarray(val_idx)
    if eval_sets is None:
        eval_sets = {k: {"val": va, "test": sp["test"]}[k] for k in cfg.get("eval_sets", ["val", "test"])}
    frac, sseed = float(cfg.get("subset_frac", 1.0)), int(cfg.get("subset_seed", 0))
    if frac < 1.0:  # stratified TRAIN-only subset; val/test untouched
        tr = stratified_subset(tr, labels, frac, sseed)
        rows = load_index(paths)
        cnt = np.bincount(labels[tr], minlength=cfg.get("num_classes", 100))
        with open(run_dir / "subset_ids.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["cache_row", "clip", "word", "label"])
            for i in tr:
                w.writerow([int(i), rows[i]["clip"], rows[i]["word"], rows[i]["label"]])
        log(f"train subset frac={frac} seed={sseed}: {len(tr)} clips, per-word {cnt.min()}-{cnt.max()} "
            f"(words with 0: {(cnt == 0).sum()})")
        if cnt.min() < 10:
            raise SystemExit(f"STOP: subset has only {cnt.min()} clips for some word (< 10)")
    if smoke_n:
        subset = smoke_n
        rs = np.random.RandomState(cfg["seed"])
        tr = rs.choice(tr, min(subset, len(tr)), replace=False)
        va = rs.choice(va, min(max(subset // 4, 50), len(va)), replace=False)
        eval_sets = {k: (va if k == "val" else rs.choice(v, min(max(subset // 4, 50), len(v)), replace=False))
                     for k, v in eval_sets.items()}

    teacher = teacher_mask = None
    if cfg.get("distill"):
        tp = teacher_path(cfg, paths)
        if dummy_teacher:
            tp = run_dir / "dummy_teacher_logits.npy"
            rs = np.random.RandomState(0)
            np.save(tp, rs.randn(len(labels), cfg.get("num_classes", 100)).astype(np.float32) * 3)
        T_ = np.load(tp)
        teacher = torch.from_numpy(T_).float().cuda()
        teacher_mask = torch.isfinite(teacher).all(1).float()
        n_tr_with = int(teacher_mask[torch.from_numpy(tr).cuda()].sum().item())
        log(f"teacher logits {tp}: {n_tr_with}/{len(tr)} training clips have teacher targets")
        cfg = dict(cfg, distill=dict(cfg["distill"], resolved_teacher_logits=str(tp), dummy=dummy_teacher))

    dl_kw = dict(num_workers=cfg["num_workers"], persistent_workers=cfg.get("persistent_workers", True))
    baug = cfg.get("boundary_aug")
    if baug and baug.get("p", 0) > 0:
        if not cfg["use_boundary"]:
            raise SystemExit("boundary_aug needs use_boundary=true")
        if "span" not in baug:  # mean word span over the official TRAIN rows (never val/test)
            rows_ = load_index(paths)
            tr_rows = [r for r in rows_ if r["official_split"] == "train"]
            baug = dict(baug, span=[float(np.mean([float(r["start"]) for r in tr_rows])),
                                    float(np.mean([float(r["end"]) for r in tr_rows]))])
        cfg = dict(cfg, boundary_aug=baug)
        log(f"boundary augmentation: {baug}")
    ds_tr = LRWARDataset(paths, tr, labels, cfg["modality"], True, cfg["use_boundary"], cfg.get("cache_ram", False),
                         cfg.get("aug"), boundary_aug=baug)
    ds_va = LRWARDataset(paths, va, labels, cfg["modality"], False, cfg["use_boundary"], False)
    dl_tr = make_loader(ds_tr, cfg["batch_size"], True, seed=cfg["seed"], **dl_kw)
    dl_va = make_loader(ds_va, cfg.get("eval_batch_size", 64), False, seed=cfg["seed"], **dl_kw)
    steps_per_epoch = len(dl_tr) // cfg.get("grad_accum", 1)

    model = build_model(cfg, paths).cuda()
    opt = build_optimizer(cfg, model)
    sched = build_scheduler(cfg, opt, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True))
    gen = torch.Generator(device="cuda"); gen.manual_seed(cfg["seed"])

    start_epoch, best, best_epoch = 0, -1.0, -1
    meta_path = run_dir / "config.json"
    meta = dict(run_id=rid, config=cfg, seed=cfg["seed"], env=env_info(), command=sys.argv, paths_file=str(paths["_file"]),
                data=dict(sinfo, n_train=int(len(tr)), n_val=int(len(va)), eval_sets={k: int(len(v)) for k, v in eval_sets.items()},
                          smoke_n=smoke_n, subset_frac=frac, subset_seed=sseed, cache_info=str(paths["cache_root"] / "cache_info.json")),
                model=dict(loaded_from=getattr(model, "loaded_from", None),
                           params=int(sum(p.numel() for p in model.parameters()))),
                steps_per_epoch=steps_per_epoch, created=time.strftime("%Y-%m-%d %H:%M:%S"), resumed=[])
    if resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"]); sched.load_state_dict(ck["scheduler"])
        start_epoch, best, best_epoch = ck["epoch"], ck["best_val_top1"], ck["best_epoch"]
        _set_rng(ck["rng"]); gen.set_state(ck["gen"])
        old = __import__("json").load(open(meta_path, encoding="utf-8"))
        meta["created"], meta["resumed"] = old.get("created"), old.get("resumed", []) + [time.strftime("%Y-%m-%d %H:%M:%S")]
        log(f"resumed {rid} after epoch {start_epoch} (best val top-1 {best:.4f} @ {best_epoch})")
    save_json(meta, meta_path)
    np.savez_compressed(run_dir / "data_indices.npz", train=tr, val=va, **{f"eval_{k}": v for k, v in eval_sets.items()})

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run_dir / "tb"))
    log_path = run_dir / "train_log.csv"
    fields = ["epoch", "lr", "train_loss", "train_top1", "val_loss", "val_top1", "val_top5", "epoch_sec", "data_sec",
              "compute_sec", "eval_sec", "peak_mem_gb", "steps"]
    if not log_path.exists() or start_epoch == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)
    log(f"{rid}: {len(tr)} train / {len(va)} val clips, {steps_per_epoch} steps/epoch, epochs {start_epoch}->{cfg['epochs']}")

    max_min = cfg.get("max_run_min")  # optional time guard (Pilot D: 25 min/run)
    for ep in range(start_epoch, cfg["epochs"]):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        lr = opt.param_groups[0]["lr"]
        st = train_epoch(model, dl_tr, opt, sched, scaler, cfg, teacher, teacher_mask, gen)
        t1 = time.perf_counter()
        if not math.isfinite(st["loss"]):
            raise SystemExit(f"DIVERGED: {rid} epoch {ep + 1} train loss {st['loss']} (stopping)")
        ve = int(cfg.get("eval_every", cfg.get("val_every", 1)))  # val_every = old name
        if (ep + 1) % ve == 0 or ep + 1 == cfg["epochs"]:
            lv, yv, _, vloss = eval_logits(model, dl_va, cfg)
            vtop1 = float((lv.argmax(1) == yv).mean())
            vtop5 = float((np.argsort(-lv, 1)[:, :5] == yv[:, None]).any(1).mean())
        else:
            vloss = vtop1 = vtop5 = float("nan")  # skipped (eval_every > 1); NaN > best is False -> best.pt untouched
        t2 = time.perf_counter()
        peak = torch.cuda.max_memory_allocated() / 1e9
        is_best = vtop1 > best
        if is_best:
            best, best_epoch = vtop1, ep + 1
            _save(dict(model=model.state_dict(), epoch=ep + 1, val_top1=vtop1, run_id=rid), run_dir / "best.pt")
        _save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                   scheduler=sched.state_dict(), epoch=ep + 1, best_val_top1=best, best_epoch=best_epoch,
                   rng=_rng_state(), gen=gen.get_state(), run_id=rid), run_dir / "last.pt")
        row = dict(epoch=ep + 1, lr=lr, train_loss=st["loss"], train_top1=st["top1"], val_loss=vloss, val_top1=vtop1,
                   val_top5=vtop5, epoch_sec=t2 - t0, data_sec=st["data_sec"], compute_sec=st["compute_sec"],
                   eval_sec=t2 - t1, peak_mem_gb=peak, steps=st["steps"])
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        for k in ["train_loss", "train_top1", "val_loss", "val_top1", "val_top5", "lr", "epoch_sec"]:
            if row[k] == row[k]:  # skip NaN
                tb.add_scalar(k, row[k], ep + 1)
        tb.flush()
        log(f"[{rid}] epoch {ep + 1}/{cfg['epochs']} train loss {st['loss']:.4f} top1 {st['top1']:.4f} | "
            f"val loss {vloss:.4f} top1 {vtop1:.4f} top5 {vtop5:.4f}{' *' if is_best else ''} | "
            f"{t2 - t0:.1f}s (data {st['data_sec']:.1f}s, compute {st['compute_sec']:.1f}s, eval {t2 - t1:.1f}s) "
            f"peak {peak:.2f} GB")
        if max_min:
            with open(log_path, newline="") as f:
                secs = [float(r["epoch_sec"]) for r in csv.DictReader(f)]
            proj = np.mean(secs) * cfg["epochs"] / 60
            if proj > max_min and ep + 1 < cfg["epochs"]:
                raise SystemExit(f"TOO SLOW: {rid} projected {proj:.1f} min for {cfg['epochs']} epochs "
                                 f"(limit {max_min} min, mean epoch {np.mean(secs):.0f}s); last.pt kept, --resume continues")
    tb.close()

    # -- final evaluation with the selected checkpoint
    sel = cfg.get("select", "best")
    ck_name = "best.pt" if sel == "best" and (run_dir / "best.pt").exists() else "last.pt"
    sd = torch.load(run_dir / ck_name, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    results = {}
    for name, idx in eval_sets.items():
        ds = LRWARDataset(paths, idx, labels, cfg["modality"], False, cfg["use_boundary"], False)
        dl = make_loader(ds, cfg.get("eval_batch_size", 64), False, num_workers=min(4, cfg["num_workers"]),
                         persistent_workers=False)
        lg, yy, ii, _ = eval_logits(model, dl, cfg)
        m, extra = compute_metrics(lg, yy, names)
        m.update(run_id=rid, eval_set=name, ckpt=ck_name, ckpt_epoch=sd.get("epoch"), split_type=cfg["split"])
        write_outputs(run_dir / f"eval_{name}_{Path(ck_name).stem}", m, extra, names, lg, yy, ii)
        results[name] = {k: v for k, v in m.items() if k != "classification_report"}
        log(f"[{rid}] {name} ({ck_name}, epoch {sd.get('epoch')}): top1 {m['top1']:.4f} top5 {m['top5']:.4f} "
            f"macroF1 {m['macro_f1']:.4f} (n={m['n']})")
    summary = dict(run_id=rid, best_val_top1=best, best_epoch=best_epoch, selected=ck_name, results=results)
    save_json(summary, run_dir / "summary.json")
    for d in (ds_tr, ds_va):
        d.close()
    if cfg.get("delete_checkpoints_when_done"):
        for f in ("last.pt", "best.pt"):
            (run_dir / f).unlink(missing_ok=True)
    elif cfg.get("delete_last_when_done"):  # finished runs keep best.pt only (saves ~400 MB/run on Drive)
        (run_dir / "last.pt").unlink(missing_ok=True)
    return summary


# ----------------------------------------------------------------------------- Phase-0 benchmark
class GpuSampler(threading.Thread):
    def __init__(self, every=0.5):
        super().__init__(daemon=True)
        self.every, self.vals, self.stop_flag = every, [], False

    def run(self):
        while not self.stop_flag:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
                self.vals.append(float(o.splitlines()[0]))
            except Exception:  # noqa
                pass
            time.sleep(self.every)

    def stop(self):
        self.stop_flag = True
        self.join(timeout=5)
        return (float(np.mean(self.vals)) if self.vals else None, float(np.max(self.vals)) if self.vals else None)


def bench_one(cfg, paths, idx, labels, bs, workers, cache_ram, steps=50, warmup=5, model=None, log=print):
    c = dict(cfg, batch_size=bs, num_workers=workers, cache_ram=cache_ram, grad_accum=1)
    ds = LRWARDataset(paths, idx, labels, c["modality"], True, c["use_boundary"], cache_ram, c.get("aug"))
    t_start = time.perf_counter()
    dl = make_loader(ds, bs, True, num_workers=workers, seed=c["seed"])
    opt = build_optimizer(c, model)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    gen = torch.Generator(device="cuda"); gen.manual_seed(0)
    model.train()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    data_t, comp_t, n_steps, first_batch = [], [], 0, None
    sampler = None
    it = iter(dl)
    try:
        while n_steps < warmup + steps:
            t0 = time.perf_counter()
            try:
                x, y, gi, b = next(it)
            except StopIteration:
                it = iter(dl); x, y, gi, b = next(it)
            t1 = time.perf_counter()
            if first_batch is None:
                first_batch = t1 - t_start
            x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True); b = b.cuda(non_blocking=True)
            xm, (ya, yb), bm, _, lam = mixup_batch(x, y, b, None, c.get("mixup_alpha", 0.4), gen)
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(xm, bm if c["use_boundary"] else None)
            loss = lam * ce(z, ya) + (1 - lam) * ce(z, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), c.get("grad_clip", 5.0))
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            n_steps += 1
            if n_steps == warmup:
                sampler = GpuSampler(); sampler.start()
            if n_steps > warmup:
                data_t.append(t1 - t0); comp_t.append(t2 - t1)
        util = sampler.stop() if sampler else (None, None)
        res = dict(ok=True, data_s=float(np.mean(data_t)), compute_s=float(np.mean(comp_t)),
                   step_s=float(np.mean(np.array(data_t) + np.array(comp_t))),
                   peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                   gpu_util_mean=util[0], gpu_util_max=util[1], first_batch_s=first_batch)
    except torch.cuda.OutOfMemoryError:
        if sampler:
            sampler.stop()
        res = dict(ok=False, error="CUDA OOM")
    finally:
        del it, dl
        opt.zero_grad(set_to_none=True)
        del opt
        ds.close()
        torch.cuda.empty_cache()
    return res


def run_benchmark(cfg, paths, batch_sizes=(16, 32, 64), workers=(0, 4, 8), cache=(False, True), n_clips=1000,
                  steps=50, log=print, out_dir=None):
    set_seed(cfg["seed"], cfg.get("deterministic", False), cfg.get("cudnn_benchmark", False))
    sp, labels, _, _ = split_indices(paths, "official", cfg["modality"])
    n_train_full, n_val_full = len(sp["train"]), len(sp["val"])
    rs = np.random.RandomState(0)
    idx = rs.choice(sp["train"], n_clips, replace=False)
    model = build_model(cfg, paths).cuda()
    rows = []
    for bs in batch_sizes:
        for w in workers:
            for cr in cache:
                log(f"benchmark bs={bs} workers={w} cache_ram={cr} ...")
                r = bench_one(cfg, paths, idx, labels, bs, w, cr, steps=steps, model=model, log=log)
                r.update(batch_size=bs, num_workers=w, cache_ram=cr)
                rows.append(r)
                log("   " + (f"step {r['step_s']:.3f}s (data {r['data_s']:.3f} / compute {r['compute_s']:.3f}) "
                             f"peak {r['peak_alloc_gb']:.2f} GB alloc, {r['peak_reserved_gb']:.2f} GB reserved, "
                             f"GPU util {r['gpu_util_mean']}" if r["ok"] else r["error"]))
    # eval throughput (forward only), for the per-epoch validation pass
    ds = LRWARDataset(paths, idx, labels, cfg["modality"], False, cfg["use_boundary"], False)
    dl = make_loader(ds, 64, False, num_workers=4, persistent_workers=False)
    predict(model, dl)  # warm-up
    t0 = time.perf_counter(); predict(model, dl); eval_per_clip = (time.perf_counter() - t0) / len(idx)
    ds.close()
    for r in rows:
        if r["ok"]:
            spe = n_train_full // r["batch_size"]
            r["steps_per_epoch"] = spe
            r["train_epoch_min"] = spe * r["step_s"] / 60
            r["epoch_min_incl_val"] = r["train_epoch_min"] + eval_per_clip * n_val_full / 60
            r["30_epochs_h"] = 30 * r["epoch_min_incl_val"] / 60
    info = dict(n_train_full=n_train_full, n_val_full=n_val_full, eval_sec_per_clip=eval_per_clip,
                subset=n_clips, measured_steps=steps, warmup_steps=5, model=cfg["name"], amp=True,
                channels_last=cfg.get("channels_last", True))
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "benchmark.csv", "w", newline="") as f:
            keys = ["batch_size", "num_workers", "cache_ram", "ok", "step_s", "data_s", "compute_s", "peak_alloc_gb",
                    "peak_reserved_gb", "gpu_util_mean", "gpu_util_max", "first_batch_s", "steps_per_epoch",
                    "train_epoch_min", "epoch_min_incl_val", "30_epochs_h", "error"]
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        save_json(dict(info=info, rows=rows, env=env_info()), out_dir / "benchmark.json")
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["official", "speaker"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--smoke_n", type=int, help="smoke test: N random train clips and a small val/test")
    ap.add_argument("--subset", type=float, default=1.0, help="stratified fraction of the TRAIN rows (val/test whole)")
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--runs_subdir", help="write the run under runs/<subdir>/ (e.g. pilot)")
    ap.add_argument("--eval_sets", nargs="*", choices=["val", "test"], help="final evaluation sets (default val test)")
    ap.add_argument("--tag")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. lr=1e-3 aug.flip=0")
    ap.add_argument("--dummy_teacher", action="store_true", help="random teacher logits (smoke test of E5 code path)")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--bench_steps", type=int, default=50)
    ap.add_argument("--bench_bs", type=int, nargs="*", default=[16, 32, 64])
    ap.add_argument("--bench_workers", type=int, nargs="*", default=[0, 4, 8])
    a = ap.parse_args()
    over = parse_set(a.set)
    if a.split:
        over["split"] = a.split
    if a.epochs:
        over["epochs"] = a.epochs
    if a.subset < 1.0:
        over.update(subset_frac=a.subset, subset_seed=a.subset_seed)
    if a.runs_subdir:
        over["runs_subdir"] = a.runs_subdir
    if a.eval_sets is not None:
        over["eval_sets"] = a.eval_sets
    cfg = load_config(a.config, over)
    paths = load_paths()
    if a.benchmark:
        rows, info = run_benchmark(cfg, paths, a.bench_bs, a.bench_workers, steps=a.bench_steps,
                                   out_dir=paths["runs_root"] / "benchmark" / cfg["name"])
        print(info)
        return
    train_run(cfg, tag=a.tag, resume=a.resume, overwrite=a.overwrite, smoke_n=a.smoke_n, paths=paths,
              dummy_teacher=a.dummy_teacher)


if __name__ == "__main__":
    main()
