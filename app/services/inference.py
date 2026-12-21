"""Real PyTorch inference service for E_Baseline, E1, E2, E3, and E5.

E4 (audio teacher) is intentionally excluded from visual inference.
English LRW pretrained checkpoints are initialization weights only and are
never accepted as completed 100-class Arabic classifiers.
"""
from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

from app import config
from app.services.model_registry import ModelMetadata
from app.services.preprocessing import (
    PreprocessingUnavailable,
    check_preprocessing_readiness,
    preprocess_video_for_model,
)
from app.services.vocabulary import load_vocabulary

VISUAL_MODEL_IDS = ("E_Baseline", "E1", "E2", "E3", "E5")
_ENGLISH_INIT_PREFIXES = ("lrw_resnet18_dctcn_",)


class RealInferenceUnavailable(RuntimeError):
    """Raised when torch, preprocessing, or verified Arabic weights are missing."""


def _is_english_init_file(path: Path) -> bool:
    return path.name.lower().startswith(_ENGLISH_INIT_PREFIXES)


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


def _build_model(model_id: str, model_registry: dict[str, ModelMetadata]) -> Any:
    if model_id == "E_Baseline":
        from src.models.e_baseline import DaouVO

        return DaouVO(num_classes=100, dropout=0.2)

    from src.models.visual import visual_model

    use_boundary = bool(model_registry[model_id]["requires_boundary_input"])
    return visual_model(init="random", use_boundary=use_boundary, num_classes=100, dropout=0.2)


@lru_cache(maxsize=6)
def _load_model_cached(model_id: str, checkpoint_path: str, device_name: str, requires_boundary: bool) -> Any:
    import torch

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise RealInferenceUnavailable(f"Checkpoint not found: {ckpt_path}")
    if _is_english_init_file(ckpt_path):
        raise RealInferenceUnavailable(
            f"{ckpt_path.name} is an English LRW initialization weight, not an Arabic classifier."
        )

    device = torch.device(device_name)
    if model_id == "E_Baseline":
        from src.models.e_baseline import DaouVO

        model = DaouVO(num_classes=100, dropout=0.2)
    else:
        from src.models.visual import visual_model

        model = visual_model(init="random", use_boundary=requires_boundary, num_classes=100, dropout=0.2)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(payload)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _select_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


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

    start_time: float | None = None
    end_time: float | None = None
    if timing:
        start_time = float(timing["start_time"])
        end_time = float(timing["end_time"])

    started_at = perf_counter()
    try:
        prep = preprocess_video_for_model(
            video_path,
            start_time=start_time,
            end_time=end_time,
            variable_length=(model_id == "E_Baseline"),
            create_preview=create_preview,
        )
    except PreprocessingUnavailable as exc:
        raise RealInferenceUnavailable(str(exc)) from exc

    import torch

    device_name = _select_device()
    model_meta = model_registry[model_id]
    requires_boundary = bool(model_meta["requires_boundary_input"])
    model = _load_model_cached(model_id, str(ckpt), device_name, requires_boundary)

    video_t = torch.from_numpy(prep["video_tensor"]).unsqueeze(0).to(device_name)
    boundary_t = (
        torch.from_numpy(prep["boundary"]).unsqueeze(0).to(device_name)
        if requires_boundary
        else None
    )

    with torch.inference_mode():
        if model_id == "E_Baseline":
            lengths = torch.tensor([video_t.size(1)], dtype=torch.long, device=device_name)
            logits = model(video_t, lengths=lengths)
        elif requires_boundary:
            logits = model(video_t, boundary=boundary_t)
        else:
            logits = model(video_t)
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
        "processing_time_seconds": perf_counter() - started_at,
        "mouth_preview_reference": prep["mouth_preview_path"],
        "device": device_name,
        "checkpoint_path": str(ckpt),
        "frames_used": int(prep["video_tensor"].shape[0]),
        "faces_detected": int(prep["n_detected"]),
        "simulated": False,
    }
