"""Shared helpers: paths, configs (YAML with `base:` inheritance), seeding, environment info."""
import copy
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- paths
def load_paths(path=None):
    """Read configs/paths.yaml (or $LRWAR_PATHS). Relative entries are resolved against the project root."""
    p = Path(path or os.environ.get("LRWAR_PATHS", PROJECT_ROOT / "configs" / "paths.yaml"))
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    raw = yaml.safe_load(open(p, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        q = Path(v)
        out[k] = q if q.is_absolute() else (PROJECT_ROOT / q)
    out["_file"] = p
    return out


def add_third_party(paths=None):
    tp = str((paths or load_paths())["third_party_tcn"])
    if tp not in sys.path:
        sys.path.insert(0, tp)


# ----------------------------------------------------------------------------- configs
def _deep_update(base, upd):
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path, overrides=None):
    """YAML config; a `base: other.yaml` key (relative to this file) is loaded first and overridden."""
    path = Path(path)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path) if not path.exists() else path.resolve()
    cfg = yaml.safe_load(open(path, encoding="utf-8")) or {}
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _deep_update(base, cfg)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    cfg["_config_file"] = str(path.relative_to(PROJECT_ROOT)) if PROJECT_ROOT in path.parents else str(path)
    return cfg


def parse_set(pairs):
    """['a.b=1', 'lr=3e-4'] -> nested dict with YAML-parsed values."""
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        d = out
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        try:
            val = yaml.safe_load(v)
            if isinstance(val, dict) and v.lstrip().startswith("{") and not v.rstrip().endswith("}"):
                val = v  # e.g. "{runs_root}/x.npy" is a path template, not a mapping
        except yaml.YAMLError:
            val = v  # plain string (path templates etc.)
        if isinstance(val, str):  # YAML 1.1 reads "6e-4" (no dot) as a string: parse numbers explicitly
            try:
                val = float(val) if any(c in val.lower() for c in ".e") or val.lower() in ("inf", "nan") else int(val)
            except ValueError:
                pass
        d[ks[-1]] = val
    return out


# ----------------------------------------------------------------------------- seeding / env
def set_seed(seed, deterministic=False, benchmark=False):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = bool(benchmark) and not deterministic  # cfg cudnn_benchmark (code default off)
    torch.backends.cudnn.deterministic = deterministic


def env_info():
    import torch
    info = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cpu_count=os.cpu_count(), numpy=np.__version__)
    for mod in ["sklearn", "cv2", "yaml", "tensorboard", "matplotlib"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa
            pass
    return info


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def load_labels(paths=None):
    """Class order = the dataset's sorted_labels.txt; a copy lives in the cache so Colab needs no raw data."""
    paths = paths or load_paths()
    for p in (paths["cache_root"] / "sorted_labels.txt", paths["raw_root"] / "sorted_labels.txt"):
        if p.exists():
            return p.read_text(encoding="utf-8").split()
    raise FileNotFoundError("sorted_labels.txt not found in cache_root or raw_root")
