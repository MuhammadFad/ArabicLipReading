"""Multi-model comparison using real PyTorch inference with failure isolation."""
from __future__ import annotations

from typing import Any

from app.services.inference import RealInferenceUnavailable, run_real_inference
from app.services.model_registry import ModelMetadata


def run_real_comparison(
    video_path: str,
    model_ids: list[str],
    timing: dict[str, object],
    model_registry: dict[str, ModelMetadata],
) -> dict[str, Any]:
    """Run genuine inference per requested model without falling back to simulation."""
    if not model_ids:
        raise ValueError("Select at least one model to compare.")

    successes: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for model_id in dict.fromkeys(model_ids):
        try:
            result = run_real_inference(
                video_path,
                model_id,
                timing,
                model_registry,
                create_preview=False,
            )
        except (RealInferenceUnavailable, ValueError, FileNotFoundError) as exc:
            failures.append({"model_id": model_id, "message": str(exc)})
        else:
            successes.append(result)

    return {
        "successes": successes,
        "failures": failures,
        "simulated": False,
    }
