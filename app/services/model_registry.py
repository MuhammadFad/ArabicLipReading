"""Load and validate the app's visual-model metadata registry."""
import json
from pathlib import Path
from typing import TypedDict


class ModelMetadata(TypedDict):
    model_id: str
    display_name: str
    short_description: str
    architecture: str
    requires_boundary_input: bool
    real_inference_available: bool
    selectable_for_mock: bool
    checkpoint_reference: str | None
    family: str
    run_dir: str | None


MODEL_FAMILIES = ("dctcn", "daou_vo")


def load_model_registry(path: Path) -> dict[str, ModelMetadata]:
    """Return registry entries keyed by model ID, rejecting incomplete metadata."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, list):
        raise ValueError(f"Model registry must contain a JSON list: {path}")

    required_strings = (
        "model_id",
        "display_name",
        "short_description",
        "architecture",
    )
    required_booleans = (
        "requires_boundary_input",
        "real_inference_available",
        "selectable_for_mock",
    )
    registry: dict[str, ModelMetadata] = {}
    for entry in document:
        if not isinstance(entry, dict):
            raise ValueError("Each model registry entry must be a JSON object")
        if any(not isinstance(entry.get(key), str) or not entry[key].strip() for key in required_strings):
            raise ValueError(f"Model registry entry has missing string metadata: {entry!r}")
        if any(not isinstance(entry.get(key), bool) for key in required_booleans):
            raise ValueError(f"Model registry entry has missing boolean metadata: {entry!r}")

        model_id = entry["model_id"]
        if model_id in registry:
            raise ValueError(f"Duplicate model ID in registry: {model_id}")
        checkpoint = entry.get("checkpoint_reference")
        if checkpoint is not None and not isinstance(checkpoint, str):
            raise ValueError(f"Invalid checkpoint reference for {model_id}")
        if entry["real_inference_available"] and not checkpoint:
            raise ValueError(f"Real inference requires a checkpoint reference for {model_id}")
        family = entry.get("family", "daou_vo" if model_id == "E_Baseline" else "dctcn")
        if family not in MODEL_FAMILIES:
            raise ValueError(f"Unknown model family for {model_id}: {family!r}")
        run_dir = entry.get("run_dir")
        if run_dir is not None and (not isinstance(run_dir, str) or not run_dir.strip()):
            raise ValueError(f"Invalid run_dir for {model_id}")

        registry[model_id] = ModelMetadata(
            model_id=model_id,
            display_name=entry["display_name"],
            short_description=entry["short_description"],
            architecture=entry["architecture"],
            requires_boundary_input=entry["requires_boundary_input"],
            real_inference_available=entry["real_inference_available"],
            selectable_for_mock=entry["selectable_for_mock"],
            checkpoint_reference=checkpoint,
            family=family,
            run_dir=run_dir,
        )

    if not registry:
        raise ValueError("Model registry must contain at least one visual model")
    return registry
