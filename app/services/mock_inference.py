"""Development-only deterministic predictions for exercising the Lip Reader UI."""
from time import perf_counter
from typing import TypedDict

from app.services.model_registry import ModelMetadata
from app.services.video import validate_interval


class TopPrediction(TypedDict):
    arabic_word: str
    english_translation: str
    probability: float


class MockPrediction(TypedDict):
    model_id: str
    predicted_arabic_word: str
    english_translation: str
    confidence: float
    top_five: list[TopPrediction]
    processing_time_seconds: float
    mouth_preview_reference: None
    simulated: bool


_CLASS_WORDS = (
    ("الحكومة", "government"),
    ("الرئيس", "president"),
    ("السلام", "peace"),
    ("العاصمة", "capital"),
    ("الدفاع", "defense"),
)

_MODEL_PROBABILITIES = {
    "E_Baseline": (0.57, 0.18, 0.11, 0.08, 0.06),
    "E1": (0.52, 0.20, 0.12, 0.09, 0.07),
    "E2": (0.62, 0.16, 0.10, 0.07, 0.05),
    "E3": (0.59, 0.17, 0.11, 0.08, 0.05),
    "E5": (0.60, 0.17, 0.10, 0.08, 0.05),
}


class MockInferenceUnavailable(RuntimeError):
    """Raised when an explicitly enabled development mock is not available."""


def run_mock_inference(
    video_reference: str,
    model_id: str,
    timing: dict[str, object],
    model_registry: dict[str, ModelMetadata],
    *,
    enabled: bool,
) -> MockPrediction:
    """Return a deterministic illustrative result without inspecting video pixels."""
    if not enabled:
        raise MockInferenceUnavailable(
            "Simulated inference is disabled; no real inference service is connected."
        )
    if not video_reference:
        raise ValueError("A video reference is required.")
    if model_id not in model_registry or model_id not in _MODEL_PROBABILITIES:
        raise ValueError(f"Unknown mock model: {model_id}")
    model = model_registry[model_id]
    if not model["selectable_for_mock"]:
        raise ValueError(f"Model {model_id} is not enabled for simulated inference.")
    try:
        start_time = float(timing["start_time"])
        end_time = float(timing["end_time"])
        timing_source = str(timing["timing_source"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Valid word timing metadata is required.") from exc
    validate_interval(start_time, end_time, duration=end_time)
    if timing_source not in {"annotated", "automatic", "manual"}:
        raise ValueError("Timing source must be annotated, automatic, or manual.")

    started_at = perf_counter()
    predictions: list[TopPrediction] = [
        {
            "arabic_word": word,
            "english_translation": translation,
            "probability": probability,
        }
        for (word, translation), probability in zip(
            _CLASS_WORDS,
            _MODEL_PROBABILITIES[model_id],
            strict=True,
        )
    ]
    predictions.sort(key=lambda result: result["probability"], reverse=True)

    return MockPrediction(
        model_id=model_id,
        predicted_arabic_word=predictions[0]["arabic_word"],
        english_translation=predictions[0]["english_translation"],
        confidence=predictions[0]["probability"],
        top_five=predictions,
        processing_time_seconds=perf_counter() - started_at,
        mouth_preview_reference=None,
        simulated=True,
    )
