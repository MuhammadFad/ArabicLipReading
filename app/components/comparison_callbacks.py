"""Session-scoped callbacks and HTML rendering for model comparisons (real inference, or the opt-in mock)."""
import html
from pathlib import Path

from app import config
from app.components.lip_reader_callbacks import MODE_CUSTOM, MODE_DATASET, MODEL_REGISTRY
from app.services.inference import real_inference_status
from app.services.mock_comparison import MockComparison, run_mock_comparison
from app.services.mock_inference import MockPrediction, MockInferenceUnavailable
from app.services.real_comparison import run_real_comparison
from app.services.video import (
    inspect_video,
    resolve_video_path,
    same_video_file,
    validate_interval,
)

MODEL_IDS = list(MODEL_REGISTRY)
DEFAULT_MODELS = [m for m in ("E5b", "E3_C4", "E2", "E_Baseline") if m in MODEL_REGISTRY] or MODEL_IDS[:3]


def _model_label(model_id: str) -> str:
    model = MODEL_REGISTRY.get(model_id)
    if model is None:
        return model_id
    return f"{model_id} · {model['display_name']}"


def empty_comparison_html() -> str:
    """Return the neutral comparison state before evaluation or after invalidation."""
    return """
    <section class="comparison-empty-state" role="status" aria-live="polite">
      <div class="comparison-empty-mark" aria-hidden="true">
        <svg viewBox="0 0 40 40">
          <path d="M7 32V8M7 32h27M13 25h5v-8h-5v8Zm9 0h5V11h-5v14Zm9 0h5V5h-5v20Z"
                fill="none" stroke="currentColor" stroke-width="1.7"
                stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </div>
      <h3>No comparison results</h3>
      <p>Prepare a video and word interval in Lip Reader, select models, then run a comparison.</p>
    </section>
    """


def _error_html(message: str) -> str:
    return (
        '<div class="comparison-error" role="alert">'
        f"{html.escape(message)}</div>"
    )


def _input_summary(
    mode: str | None,
    video_state: dict[str, object] | None,
    timing: dict[str, object] | None,
) -> str:
    if not isinstance(video_state, dict) or not isinstance(timing, dict):
        return (
            '<div class="comparison-input-status" role="status">'
            "<strong>No shared video is ready.</strong> "
            "Choose Dataset Demo or Custom Recording in Lip Reader and set a valid word interval."
            "</div>"
        )
    try:
        start = float(timing["start_time"])
        end = float(timing["end_time"])
        duration = float(video_state["duration_seconds"])
        validate_interval(start, end, duration)
    except (KeyError, TypeError, ValueError):
        return (
            '<div class="comparison-input-status" role="status">'
            "The shared video timing is incomplete. Reconfigure it in Lip Reader."
            "</div>"
        )
    if video_state.get("mode") != mode:
        return (
            '<div class="comparison-input-status" role="status">'
            "The shared video mode changed. Reconfigure it in Lip Reader."
            "</div>"
        )
    input_mode = "Dataset Demo" if mode == MODE_DATASET else "Custom Recording"
    if timing.get("timing_source") == "automatic":
        timing_text = f"No timestamps · whole clip of {duration:.3f} s + average training word span"
    else:
        timing_text = f"Word interval {start:.3f}–{end:.3f} s of {duration:.3f} s"
    return (
        '<div class="comparison-input-status is-ready" role="status">'
        f"<strong>{html.escape(input_mode)}</strong>"
        f'<span dir="ltr">{html.escape(timing_text)}</span>'
        "</div>"
    )


def invalidate_comparison(
    mode: str | None,
    video_state: dict[str, object] | None,
    timing: dict[str, object] | None,
) -> tuple[str, str, None, str]:
    """Clear session results when the shared video or timing changes."""
    return empty_comparison_html(), "", None, _input_summary(mode, video_state, timing)


def reset_comparison() -> tuple[list[str], str, str, None]:
    """Reset model selections and remove comparison results for this session."""
    defaults = DEFAULT_MODELS if config.DEVELOPMENT_MODE else []
    return defaults, empty_comparison_html(), "", None


def _validated_comparison_input(
    mode: str | None,
    video_reference: object,
    video_state: object,
    timing: object,
) -> tuple[str, dict[str, object]]:
    if mode not in {MODE_CUSTOM, MODE_DATASET}:
        raise ValueError("Select a video input mode in Lip Reader.")
    if not isinstance(video_state, dict) or not isinstance(timing, dict):
        raise ValueError("Prepare a valid video and word interval in Lip Reader first.")

    reference = resolve_video_path(video_reference)
    state = resolve_video_path(video_state.get("path"))
    if not reference or not state:
        raise ValueError("The shared video changed. Return to Lip Reader and validate it again.")
    reference_path = Path(reference).expanduser().resolve()
    state_path = Path(state).expanduser().resolve()
    if mode != MODE_DATASET and not same_video_file(reference_path, state_path):
        raise ValueError("The shared video changed. Return to Lip Reader and validate it again.")
    if video_state.get("mode") != mode:
        raise ValueError("The shared video mode changed. Return to Lip Reader and validate it again.")

    metadata = inspect_video(
        state_path,
        max_size_bytes=config.MAX_VIDEO_SIZE_BYTES,
        max_duration_seconds=config.MAX_VIDEO_DURATION_SECONDS,
    )
    try:
        start_time = float(timing["start_time"])
        end_time = float(timing["end_time"])
        timing_source = str(timing["timing_source"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Set a valid word interval in Lip Reader before comparing.") from exc
    validate_interval(start_time, end_time, metadata["duration_seconds"])
    if timing_source not in {"annotated", "automatic", "manual"}:
        raise ValueError("The shared word timing source is invalid.")

    normalized_timing: dict[str, object] = {
        "start_time": start_time,
        "end_time": end_time,
        "timing_source": timing_source,
    }
    return metadata["path"], normalized_timing


def _prediction_row(result: MockPrediction) -> str:
    return (
        "<tr>"
        f"<th scope=\"row\">{html.escape(_model_label(result['model_id']))}</th>"
        f'<td lang="ar" dir="rtl">{html.escape(result["predicted_arabic_word"])}</td>'
        f"<td>{html.escape(result['english_translation'])}</td>"
        f'<td class="metric-cell">{result["confidence"]:.1%}</td>'
        f'<td class="metric-cell">{result["processing_time_seconds"] * 1000:.2f} ms</td>'
        f'<td class="metric-cell">{html.escape(_protocol_short(result))}</td>'
        "</tr>"
    )


def _protocol_short(result: MockPrediction) -> str:
    protocol = str(result.get("protocol", "simulated" if result.get("simulated", True) else ""))
    text = {"with_timestamps": "with timestamps", "no_timestamps": "no timestamps",
            "no_timestamps_clip_centre": "no timestamps, long clip (not evaluated)"}.get(protocol, protocol)
    if not result.get("simulated", True):
        text += f" · {int(result.get('frames_used', 0))} frames"
    return text


def render_comparison(result: MockComparison) -> str:
    """Render successful predictions, per-model failures, confidence bars, and top fives."""
    successes = result["successes"]
    failures = result["failures"]
    predictions_by_model = {prediction["model_id"]: prediction for prediction in successes}
    failure_by_model = {failure["model_id"]: failure for failure in failures}
    rows: list[str] = []
    model_order = [
        *MODEL_IDS,
        *(model_id for model_id in failure_by_model if model_id not in MODEL_IDS),
    ]
    for model_id in model_order:
        prediction = predictions_by_model.get(model_id)
        if prediction:
            rows.append(_prediction_row(prediction))
            continue
        failure = failure_by_model.get(model_id)
        if failure:
            rows.append(
                '<tr class="comparison-failed-row">'
                f'<th scope="row">{html.escape(_model_label(model_id))}</th>'
                '<td colspan="5">Unavailable: '
                f"{html.escape(failure['message'])}</td></tr>"
            )

    successful_words = {prediction["predicted_arabic_word"] for prediction in successes}
    if len(successes) < 2:
        agreement_class = "agreement-unavailable"
        agreement_text = "Agreement cannot be assessed with fewer than two successful models."
    elif len(successful_words) == 1:
        agreement_class = "agreement"
        agreement_text = (
            "Selected models agree on "
            f"{html.escape(successes[0]['predicted_arabic_word'])}."
        )
    else:
        agreement_class = "disagreement"
        agreement_text = "Selected models disagree on the predicted word."

    chart_items = "".join(
        '<div class="confidence-item">'
        f'<span class="confidence-model">{html.escape(_model_label(item["model_id"]))}</span>'
        '<div class="confidence-track" role="progressbar" '
        f'aria-label="{html.escape(_model_label(item["model_id"]))} confidence" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{item["confidence"] * 100:.1f}">'
        f'<span class="confidence-fill" style="width:{item["confidence"] * 100:.1f}%"></span>'
        "</div>"
        f'<span class="metric-cell">{item["confidence"]:.1%}</span>'
        "</div>"
        for item in successes
    )
    top_fives = "".join(
        '<details class="top-five-details">'
        f"<summary>{html.escape(_model_label(item['model_id']))} · top five</summary>"
        '<ol class="top-five-list">'
        + "".join(
            "<li>"
            f'<span lang="ar" dir="rtl">{html.escape(candidate["arabic_word"])}</span>'
            f"<span>{html.escape(candidate['english_translation'])}</span>"
            f'<span class="metric-cell">{candidate["probability"]:.1%}</span>'
            "</li>"
            for candidate in item["top_five"]
        )
        + "</ol></details>"
        for item in successes
    )
    if not rows:
        rows.append(
            '<tr><td colspan="6">No successful predictions. '
            "Review the model statuses above and try again.</td></tr>"
        )

    banner = (
        '<div class="simulation-label">SIMULATED UI OUTPUT · NOT RESEARCH FINDINGS</div>'
        if result.get("simulated", True)
        else '<div class="simulation-label">REAL PYTORCH INFERENCE OUTPUT</div>'
    )
    return (
        '<section class="comparison-results" aria-live="polite">'
        f"{banner}"
        f'<div class="agreement-banner {agreement_class}" role="status">{agreement_text}</div>'
        '<p class="comparison-caveat">Agreement and confidence are descriptive only; '
        "neither indicates correctness or research performance.</p>"
        '<div class="comparison-table-wrap"><table class="comparison-table">'
        "<thead><tr><th>Model name</th><th>Predicted Arabic word</th>"
        "<th>English translation</th><th>Confidence</th><th>Processing time</th><th>Input</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        '<section class="confidence-chart"><h4>'
        + ("Simulated confidence comparison" if result.get("simulated", True) else "Softmax confidence comparison")
        + "</h4>"
        f'<div class="confidence-list">{chart_items}</div></section>'
        '<section class="top-five-section"><h4>Per-model top-five predictions</h4>'
        f'<div class="top-five-grid">{top_fives}</div></section>'
        "</section>"
    )


def compare_models(
    mode: str | None,
    custom_video: object,
    dataset_video: object,
    video_state: object,
    timing: object,
    selected_models: list[str] | None,
) -> tuple[str, str, MockComparison | None]:
    """Validate shared Lip Reader input; run real inference when any selected model is ready, else the mock."""
    if not selected_models:
        message = "Select at least one model to compare."
        return empty_comparison_html(), _error_html(message), None
    live = real_inference_status(MODEL_REGISTRY)
    any_real = any(live.get(mid, {}).get("available") for mid in selected_models)
    if not any_real and not config.SIMULATED_INFERENCE_ENABLED:
        message = (
            "Simulated inference is disabled and no selected model has verified "
            "Arabic-trained weights and preprocessing ready."
        )
        return empty_comparison_html(), _error_html(message), None

    video_reference = dataset_video if mode == MODE_DATASET else custom_video
    try:
        path, normalized_timing = _validated_comparison_input(
            mode,
            video_reference,
            video_state,
            timing,
        )
        if any_real:
            comparison = run_real_comparison(
                path,
                selected_models,
                normalized_timing,
                MODEL_REGISTRY,
            )
        else:
            comparison = run_mock_comparison(
                path,
                selected_models,
                normalized_timing,
                MODEL_REGISTRY,
                enabled=True,
            )
    except (ValueError, MockInferenceUnavailable) as exc:
        return empty_comparison_html(), _error_html(str(exc)), None

    return (
        render_comparison(comparison),
        "",
        comparison,
    )


def update_input_summary(
    mode: str | None,
    video_state: dict[str, object] | None,
    timing: dict[str, object] | None,
) -> str:
    """Refresh the shared-input summary without retaining old comparison results."""
    return _input_summary(mode, video_state, timing)


def update_from_shared_input(
    mode: str | None,
    video_state: dict[str, object] | None,
    timing: dict[str, object] | None,
) -> tuple[str, str, None, str]:
    """Return a cleared result state and the latest shared-input summary."""
    return invalidate_comparison(mode, video_state, timing)
