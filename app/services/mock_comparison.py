"""Development-only multi-model comparison using the simulated inference service."""
from typing import TypedDict

from app.services.mock_inference import (
    MockInferenceUnavailable,
    MockPrediction,
    run_mock_inference,
)
from app.services.model_registry import ModelMetadata


class ModelFailure(TypedDict):
    model_id: str
    message: str


class MockComparison(TypedDict):
    successes: list[MockPrediction]
    failures: list[ModelFailure]


def run_mock_comparison(
    video_reference: str,
    model_ids: list[str],
    timing: dict[str, object],
    model_registry: dict[str, ModelMetadata],
    *,
    enabled: bool,
) -> MockComparison:
    """Run each requested mock independently so one expected failure cannot erase others."""
    if not model_ids:
        raise ValueError("Select at least one model to compare.")

    successes: list[MockPrediction] = []
    failures: list[ModelFailure] = []
    for model_id in dict.fromkeys(model_ids):
        try:
            result = run_mock_inference(
                video_reference,
                model_id,
                timing,
                model_registry,
                enabled=enabled,
            )
        except (MockInferenceUnavailable, ValueError) as exc:
            failures.append(ModelFailure(model_id=model_id, message=str(exc)))
        else:
            successes.append(result)

    return MockComparison(successes=successes, failures=failures)
