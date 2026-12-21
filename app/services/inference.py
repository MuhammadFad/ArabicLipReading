"""Real PyTorch inference for the trained Arabic visual models in app/data/models.json.

E4 (audio teacher) is intentionally excluded from visual inference.
English LRW pretrained checkpoints are initialization weights only and are
never accepted as completed 100-class Arabic classifiers.

Checkpoint lookup order per model: SHAFAH_CKPT_<MODEL_ID> -> SHAFAH_MODELS_DIR (<id>.pt, <id>/best.pt) ->
the registry's ``checkpoint_reference`` (the run's best.pt under runs/, relative to the repository) ->
SHAFAH_HF_MODEL_REPO. Inputs follow the evaluated protocols in src/eval_test.py (see app/services/preprocessing).
"""
from __future__ import annotations

import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

# Windows: torch must load its DLLs before cv2/dlib do, or `import torch` later fails with WinError 127
# (fbgemm.dll). Import it here, before app.services.preprocessing can pull in cv2.
if importlib.util.find_spec("torch") is not None:
    import torch  # noqa: F401

from app import config
from app.services.model_registry import ModelMetadata, load_model_registry
from app.services.preprocessing import (
    PreprocessingUnavailable,
    check_preprocessing_readiness,
    preprocess_video_for_model,
)
from app.services.vocabulary import load_vocabulary

EXCLUDED_MODEL_IDS = ("E4",)  # audio teacher: not a lip-reading model
VISUAL_MODEL_IDS = tuple(
    m for m in load_model_registry(config.MODEL_REGISTRY_PATH) if m not in EXCLUDED_MODEL_IDS
)
_ENGLISH_INIT_PREFIXES = ("lrw_resnet18_dctcn_",)
TIMESTAMP_SOURCES = ("annotated", "manual")  # timing the user/dataset vouches for -> with_timestamps protocol


class RealInferenceUnavailable(RuntimeError):
    """Raised when torch, preprocessing, or verified Arabic weights are missing."""


def _is_english_init_file(path: Path) -> bool:
    return path.name.lower().startswith(_ENGLISH_INIT_PREFIXES)


def _registry_reference(model_id: str) -> Path | None:
    entry = load_model_registry(config.MODEL_REGISTRY_PATH).get(model_id)
    ref = entry and entry.get("checkpoint_reference")
    if not ref:
        return None
    path = Path(ref).expanduser()
    return path if path.is_absolute() else config.REPOSITORY_DIR / path


def resolve_checkpoint_path(model_id: str) -> Path | None:
    """Locate an Arabic-trained checkpoint for ``model_id`` without guessing."""
    if model_id not in VISUAL_MODEL_IDS:
        return None

    env_key = f"SHAFAH_CKPT_{model_id.upper()}"
    explicit = os.environ.get(env_key, "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file() and not _is_english_init_file(path):
            return path
        return None

    candidates = [
        config.ARABIC_CHECKPOINTS_DIR / f"{model_id}.pt",
        config.ARABIC_CHECKPOINTS_DIR / f"{model_id}.pth",
        config.ARABIC_CHECKPOINTS_DIR / model_id / "best.pt",
        config.ARABIC_CHECKPOINTS_DIR / model_id / "best.pth",
    ]
    if config.USE_REGISTRY_CHECKPOINTS:
        ref = _registry_reference(model_id)
        if ref is not None:
            candidates.append(ref)
    for candidate in candidates:
        if candidate.is_file() and not _is_english_init_file(candidate):
            return candidate

    if config.HF_MODEL_REPO:
        try:
            from huggingface_hub import hf_hub_download

            filename = os.environ.get(f"SHAFAH_HF_FILE_{model_id.upper()}", f"{model_id}/best.pt")
            downloaded = hf_hub_download(
                repo_id=config.HF_MODEL_REPO,
                filename=filename,
            )
            path = Path(downloaded)
            if path.is_file() and not _is_english_init_file(path):
                return path
        except Exception:
            return None

    return None


def real_inference_status(model_registry: dict[str, ModelMetadata]) -> dict[str, dict[str, Any]]:
    """Report per-model real-inference availability honestly."""
    has_torch = importlib.util.find_spec("torch") is not None
    prep = check_preprocessing_readiness()
    status: dict[str, dict[str, Any]] = {}
    for model_id in model_registry:
        ckpt = resolve_checkpoint_path(model_id)
        reasons: list[str] = []
        if not has_torch:
            reasons.append("PyTorch (torch) not installed")
        if not prep["ready"]:
            reasons.append("missing preprocessing deps: " + ", ".join(prep["missing"]))
        if ckpt is None:
            reasons.append(
                f"no Arabic-trained checkpoint found (set SHAFAH_CKPT_{model_id.upper()} "
                "or SHAFAH_MODELS_DIR / SHAFAH_HF_MODEL_REPO)"
            )
        status[model_id] = {
            "available": has_torch and prep["ready"] and ckpt is not None,
            "checkpoint_path": str(ckpt) if ckpt else None,
            "has_torch": has_torch,
            "preprocessing_ready": prep["ready"],
            "reasons": reasons,
        }
    return status


def _extract_state_dict(checkpoint_obj: Any) -> dict[str, Any]:
    if not isinstance(checkpoint_obj, dict):
        raise ValueError("Checkpoint must be a dictionary containing model weights.")
    for key in ("model", "model_state_dict", "state_dict"):
        if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
            return checkpoint_obj[key]
    # Assume bare state dict if values look like tensors.
    return checkpoint_obj


def _run_config(checkpoint_path: Path) -> dict[str, Any] | None:
    """The training config saved next to best.pt (runs/<run>/config.json), if present."""
    f = checkpoint_path.parent / "config.json"
    if not f.is_file():
        return None
    meta = json.loads(f.read_text(encoding="utf-8"))
    return meta.get("config", meta)


def _build_model(family: str, requires_boundary: bool, run_cfg: dict[str, Any] | None) -> Any:
    num_classes = int((run_cfg or {}).get("num_classes", 100))
    dropout = float((run_cfg or {}).get("dropout", 0.2))
    if family == "daou_vo":
        from src.models.e_baseline import DaouVO

        return DaouVO(num_classes=num_classes, dropout=dropout)

    from src.models.visual import visual_model

    return visual_model(init="random", use_boundary=requires_boundary, num_classes=num_classes, dropout=dropout)


def _check_run_config(model_id: str, family: str, requires_boundary: bool, run_cfg: dict[str, Any] | None) -> None:
    """Refuse a checkpoint whose own training config contradicts the registry entry."""
    if run_cfg is None:
        return
    if family == "daou_vo":
        if run_cfg.get("architecture") != "daou_vo_mstcn":
            raise RealInferenceUnavailable(f"{model_id}: config.json is not a Daou VO (E_Baseline) run.")
        return
    if run_cfg.get("architecture") == "daou_vo_mstcn":
        raise RealInferenceUnavailable(f"{model_id}: config.json is a Daou VO run, registry says DC-TCN.")
    if run_cfg.get("modality", "video") != "video":
        raise RealInferenceUnavailable(f"{model_id}: config.json is not a video model ({run_cfg.get('modality')}).")
    if bool(run_cfg.get("use_boundary")) != requires_boundary:
        raise RealInferenceUnavailable(
            f"{model_id}: registry says boundary input {requires_boundary}, run config says "
            f"{bool(run_cfg.get('use_boundary'))}."
        )
    if run_cfg.get("zero_boundary"):
        raise RealInferenceUnavailable(f"{model_id}: zero-boundary ablation runs are not served.")


@lru_cache(maxsize=4)
def _load_model_cached(
    model_id: str,
    checkpoint_path: str,
    device_name: str,
    requires_boundary: bool,
    family: str = "dctcn",
) -> tuple[Any, dict[str, Any]]:
    import torch

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise RealInferenceUnavailable(f"Checkpoint not found: {ckpt_path}")
    if _is_english_init_file(ckpt_path):
        raise RealInferenceUnavailable(
            f"{ckpt_path.name} is an English LRW initialization weight, not an Arabic classifier."
        )

    run_cfg = _run_config(ckpt_path)
    _check_run_config(model_id, family, requires_boundary, run_cfg)
    model = _build_model(family, requires_boundary, run_cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(payload)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RealInferenceUnavailable(f"{model_id}: checkpoint does not match the architecture: {exc}") from exc
    model.to(torch.device(device_name))
    model.eval()
    info = {
        "run_id": payload.get("run_id") if isinstance(payload, dict) else None,
        "epoch": payload.get("epoch") if isinstance(payload, dict) else None,
        "val_top1": payload.get("val_top1") if isinstance(payload, dict) else None,
    }
    return model, info


def _select_device() -> str:
    import torch

    forced = config.INFERENCE_DEVICE
    if forced:
        return forced
    return "cuda" if torch.cuda.is_available() else "cpu"


def timing_to_window(timing: dict[str, object] | None) -> tuple[float | None, float | None]:
    """Annotated/manual timing -> (start, end) for the with-timestamps protocol; otherwise (None, None).

    'automatic' (or no) timing means the user gave no timestamps: the app then uses the evaluated
    no-timestamp protocol (full clip + mean train span), never the provisional centred interval.
    """
    if not timing:
        return None, None
    source = timing.get("timing_source")
    if source is not None and source not in TIMESTAMP_SOURCES:
        return None, None
    return float(timing["start_time"]), float(timing["end_time"])


def run_real_inference(
    video_path: str | Path,
    model_id: str,
    timing: dict[str, object] | None,
    model_registry: dict[str, ModelMetadata],
    *,
    create_preview: bool = True,
) -> dict[str, Any]:
    """Run genuine PyTorch inference and return vocabulary-aligned top-5 predictions.

    Raises ``RealInferenceUnavailable`` instead of falling back to mock outputs.
    """
    if model_id not in model_registry or model_id not in VISUAL_MODEL_IDS:
        raise RealInferenceUnavailable(
            f"Model '{model_id}' is not available for visual inference."
        )
    if importlib.util.find_spec("torch") is None:
        raise RealInferenceUnavailable(
            "PyTorch is not installed in the current environment."
        )
    ckpt = resolve_checkpoint_path(model_id)
    if ckpt is None:
        raise RealInferenceUnavailable(
            f"No verified Arabic-trained checkpoint found for {model_id}. "
            f"Set SHAFAH_CKPT_{model_id.upper()} or place weights under {config.ARABIC_CHECKPOINTS_DIR}."
        )

    start_time, end_time = timing_to_window(timing)

    started_at = perf_counter()
    try:
        prep = preprocess_video_for_model(
            video_path,
            start_time=start_time,
            end_time=end_time,
            create_preview=create_preview,
        )
    except PreprocessingUnavailable as exc:
        raise RealInferenceUnavailable(str(exc)) from exc
    preprocess_seconds = perf_counter() - started_at

    import torch

    device_name = _select_device()
    model_meta = model_registry[model_id]
    requires_boundary = bool(model_meta["requires_boundary_input"])
    family = str(model_meta.get("family", "daou_vo" if model_id == "E_Baseline" else "dctcn"))
    model, ckpt_info = _load_model_cached(model_id, str(ckpt), device_name, requires_boundary, family)

    video_t = torch.from_numpy(prep["video_tensor"]).unsqueeze(0).to(device_name)
    boundary_t = (
        torch.from_numpy(prep["boundary"]).unsqueeze(0).to(device_name)
        if requires_boundary
        else None
    )

    with torch.inference_mode():
        # Same call as src/eval_windows.run_model: model(x, boundary-or-None), mean over all T frames.
        logits = model(video_t.float(), boundary_t)
        probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().tolist()

    vocab = load_vocabulary()
    if len(probs) != len(vocab):
        raise RealInferenceUnavailable(
            f"Model output size ({len(probs)}) does not match vocabulary size ({len(vocab)})."
        )

    top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:5]
    top_five = [
        {
            "class_index": vocab[i]["class_index"],
            "arabic_word": vocab[i]["arabic"],
            "vocalised": vocab[i]["vocalised"],
            "transliteration": vocab[i]["transliteration"],
            "english_translation": vocab[i]["english"],
            "probability": float(probs[i]),
        }
        for i in top_indices
    ]

    return {
        "model_id": model_id,
        "predicted_arabic_word": top_five[0]["arabic_word"],
        "english_translation": top_five[0]["english_translation"],
        "confidence": top_five[0]["probability"],
        "top_five": top_five,
        "probabilities": [float(p) for p in probs],
        "processing_time_seconds": perf_counter() - started_at,
        "preprocess_seconds": preprocess_seconds,
        "mouth_preview_reference": prep["mouth_preview_path"],
        "device": device_name,
        "checkpoint_path": str(ckpt),
        "checkpoint_run_id": ckpt_info.get("run_id"),
        "checkpoint_epoch": ckpt_info.get("epoch"),
        "frames_used": int(prep["video_tensor"].shape[0]),
        "faces_detected": int(prep["n_detected"]),
        "n_source_frames": int(prep["n_frames"]),
        "source_fps": float(prep["fps"]),
        "protocol": prep["protocol"],
        "protocol_evaluated": bool(prep["protocol_evaluated"]),
        "boundary_span": (float(prep["start_time"]), float(prep["end_time"])),
        "uses_boundary": requires_boundary,
        "simulated": False,
    }
