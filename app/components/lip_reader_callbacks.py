"""Session-scoped Lip Reader callbacks and prediction-state rendering."""
import base64
import html
import math
from pathlib import Path
from typing import Any

import gradio as gr

from app import config
from app.services.inference import (
    RealInferenceUnavailable,
    real_inference_status,
    run_real_inference,
)
from app.services.logged_results import model_results_markdown
from app.services.mock_inference import (
    MockInferenceUnavailable,
    MockPrediction,
    run_mock_inference,
)
from app.services.model_registry import load_model_registry
from app.services.video import (
    VideoValidationError,
    center_interval,
    inspect_video,
    needs_normalization,
    normalize_video_25fps,
    resolve_video_path,
    same_video_file,
    validate_interval,
)

MODE_CUSTOM = "Custom Recording"
MODE_DATASET = "Dataset Demo"
SOURCE_LABELS = {
    "Annotated": "annotated",
    "Automatic": "automatic",
    "Manual": "manual",
}

MODEL_REGISTRY = load_model_registry(config.MODEL_REGISTRY_PATH)
# Default: E5b, the best VALIDATION top-1 without timestamps (94.13%, src/eval_test.py --split val --dry_run);
# never chosen on test.
DEFAULT_MODEL_ID = "E5b" if "E5b" in MODEL_REGISTRY else next(iter(MODEL_REGISTRY))
DATASET_EXAMPLES = {
    str(example["example_id"]): example for example in config.DATASET_EXAMPLES
}


def empty_prediction_html() -> str:
    """Return the neutral result state shown before a request or after invalidation."""
    return """
    <section class="prediction-state empty-prediction" aria-live="polite">
      <div class="state-mark" aria-hidden="true">
        <svg viewBox="0 0 40 40">
          <path d="M8 9h24a3 3 0 0 1 3 3v15a3 3 0 0 1-3 3H18l-7 5v-5H8a3 3 0 0 1-3-3V12a3 3 0 0 1 3-3Z"
                fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>
          <path d="M13 20c2.4-2.8 4.7-4.2 7-4.2s4.6 1.4 7 4.2c-2.4 2.8-4.7 4.2-7 4.2s-4.6-1.4-7-4.2Z"
                fill="none" stroke="currentColor" stroke-width="1.7"/>
        </svg>
      </div>
      <h3>No prediction yet</h3>
      <p>Choose a video and timing interval, then select Predict Word.</p>
    </section>
    """


def _error_html(message: str, *, title: str = "Unable to continue") -> str:
    return (
        '<div class="reader-alert reader-alert-error" role="alert">'
        f"<strong>{html.escape(title)}</strong>"
        f"<span>{html.escape(message)}</span>"
        "</div>"
    )


def _notice_html(message: str, *, class_name: str = "reader-notice") -> str:
    return (
        f'<div class="{class_name}" role="status">{html.escape(message)}</div>'
    )


def _duration_html(duration: float | None) -> str:
    if duration is None:
        return '<span class="duration-readout">Video duration: —</span>'
    return (
        '<span class="duration-readout">Video duration: '
        f'<strong>{duration:.3f} s</strong></span>'
    )


def _timing_feedback_html(
    interval: tuple[float, float] | None,
    source: str | None,
    *,
    duration: float | None = None,
    message: str | None = None,
) -> str:
    if message:
        return _error_html(message, title="Word timing")
    if interval is None or source is None:
        return _notice_html(
            "Load a valid video to configure word timing.",
            class_name="timing-feedback",
        )
    start_time, end_time = interval
    labels = {
        "annotated": "Annotated word interval (dataset CSV) · with-timestamps protocol",
        "automatic": "No timestamps · whole clip + average training word span (evaluated protocol)",
        "manual": "Manual word interval · with-timestamps protocol (29 frames centred on the word)",
    }
    if source == "automatic":
        # The provisional centred interval is not used by inference: show what the model actually receives.
        lo, hi = config.MEAN_WORD_SPAN_SECONDS
        start_time, end_time = (lo, hi) if not duration or duration >= hi else (0.0, duration)
    timeline = ""
    if duration and duration > 0:
        left_pct = max(0.0, min(100.0, (start_time / duration) * 100.0))
        width_pct = max(1.0, min(100.0 - left_pct, ((end_time - start_time) / duration) * 100.0))
        timeline = (
            '<div style="margin-top:8px;position:relative;height:10px;border-radius:999px;'
            'background:rgba(148,163,184,0.2);overflow:hidden;" aria-hidden="true">'
            f'<div style="position:absolute;left:{left_pct:.2f}%;width:{width_pct:.2f}%;'
            'height:100%;background:linear-gradient(90deg,#38bdf8,#818cf8);border-radius:999px;"></div>'
            "</div>"
            '<div style="display:flex;justify-content:space-between;font-size:11px;'
            'color:#94a3b8;margin-top:3px;font-family:monospace;">'
            f"<span>0.000 s</span>"
            f"<span style='color:#38bdf8;'>Start {start_time:.3f} s → End {end_time:.3f} s</span>"
            f"<span>{duration:.3f} s</span></div>"
        )
    return (
        '<div class="timing-feedback" role="status" style="flex-direction:column;align-items:stretch;">'
        '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">'
        f"<span>{html.escape(labels[source])}</span>"
        '<span class="timing-values" dir="ltr">'
        f"{start_time:.3f} s — {end_time:.3f} s</span></div>"
        f"{timeline}"
        "</div>"
    )


def model_description(model_id: str) -> str:
    """Build the model selector note from metadata and live checkpoint status."""
    model = MODEL_REGISTRY.get(model_id)
    if model is None:
        return "Select a model."
    boundary = "required" if model["requires_boundary_input"] else "not required"
    live = real_inference_status(MODEL_REGISTRY).get(model_id, {})
    if live.get("available"):
        availability = f"Real inference ready ({Path(live['checkpoint_path']).name})"
    else:
        reasons = "; ".join(live.get("reasons", [])) or "unknown reason"
        availability = f"Real inference unavailable ({reasons})"
    simulation = (
        "Selectable for illustrative simulation"
        if model["selectable_for_mock"]
        else "Not selectable for simulation"
    )
    return (
        f"**{model['display_name']}**  \n"
        f"{model['short_description']}  \n"
        f"Architecture: {model['architecture']}  \n"
        f"Boundary input: {boundary} · {availability}"
        + (f" · {simulation}" if config.SIMULATED_INFERENCE_ENABLED and not live.get("available") else "")
        + "\n\n"
        + model_results_markdown(model)
    )


def _interval_updates(
    duration: float | None,
    interval: tuple[float, float] | None,
) -> tuple[Any, Any, Any, Any]:
    maximum = duration if duration and duration > 0 else config.MAX_VIDEO_DURATION_SECONDS
    enabled = duration is not None and interval is not None
    start_time, end_time = interval if interval is not None else (0.0, 0.0)
    step = max(min(maximum / 100, 0.01), 0.001)
    return (
        gr.update(
            minimum=0,
            maximum=maximum,
            step=step,
            value=start_time,
            interactive=enabled,
        ),
        gr.update(
            minimum=0,
            maximum=maximum,
            step=step,
            value=start_time,
            interactive=enabled,
        ),
        gr.update(
            minimum=0,
            maximum=maximum,
            step=step,
            value=end_time,
            interactive=enabled,
        ),
        gr.update(
            minimum=0,
            maximum=maximum,
            step=step,
            value=end_time,
            interactive=enabled,
        ),
    )


def _can_predict(
    mode: str,
    custom_video: object,
    dataset_video: object,
    model_id: str,
    timing: dict[str, object] | None,
    video_state: dict[str, object] | None,
) -> bool:
    if not timing or not video_state:
        return False
    if model_id not in MODEL_REGISTRY:
        return False
    real_ready = real_inference_status(MODEL_REGISTRY).get(model_id, {}).get("available", False)
    if not real_ready and not config.SIMULATED_INFERENCE_ENABLED:
        return False
    expected_mode = MODE_CUSTOM if mode == MODE_CUSTOM else MODE_DATASET
    if video_state.get("mode") != expected_mode:
        return False
    active_video = custom_video if expected_mode == MODE_CUSTOM else dataset_video
    active_path = resolve_video_path(active_video)
    registered_path = video_state.get("path")
    if not active_path or not isinstance(registered_path, str):
        return False
    try:
        if expected_mode == MODE_DATASET:
            # Dataset examples are identified by the registered state; the player only shows a cached copy.
            if not Path(registered_path).is_file():
                return False
        elif not same_video_file(active_path, registered_path) or not Path(active_path).is_file():
            return False
        duration = float(video_state["duration_seconds"])
        validate_interval(
            float(timing["start_time"]),
            float(timing["end_time"]),
            duration,
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return timing.get("timing_source") in {"annotated", "automatic", "manual"}


def handle_custom_video_change(
    video_reference: object,
    model_id: str,
) -> tuple[Any, ...]:
    """Register a newly uploaded / recorded / trimmed video (bound to the Video ``change`` event).

    Webcam recordings (WebM without duration, variable frame rate) are converted once to constant-25 fps MP4 and
    the converted file is pushed back into the player, so the seek bar, the timing flags and the model all see the
    same clean file. Clean CFR MP4/MOV uploads are used as they are. The first output is the player value
    (``gr.update()`` = unchanged, which does not re-trigger ``change``).
    """
    keep_player = gr.update()
    path = resolve_video_path(video_reference)
    if not path:
        return (keep_player, *_video_change_outputs(None, model_id, None))
    player_update = keep_player
    try:
        if needs_normalization(path):
            path = str(normalize_video_25fps(path))
            player_update = path
        metadata = inspect_video(
            path,
            max_size_bytes=config.MAX_VIDEO_SIZE_BYTES,
            max_duration_seconds=config.MAX_VIDEO_DURATION_SECONDS,
        )
    except VideoValidationError as exc:
        return (
            keep_player,
            *_video_change_outputs(
                None,
                model_id,
                None,
                error=str(exc),
                can_remove=True,
            ),
        )

    start_time, end_time = center_interval(metadata["duration_seconds"])
    timing = {
        "start_time": start_time,
        "end_time": end_time,
        "timing_source": "automatic",
    }
    video_state = {
        "path": metadata["path"],
        "duration_seconds": metadata["duration_seconds"],
        "mode": MODE_CUSTOM,
        "container": metadata["container"],
        "video_codec": metadata["video_codec"],
    }
    return (
        player_update,
        *_video_change_outputs(
            video_state,
            model_id,
            timing,
            duration=metadata["duration_seconds"],
            interval=(start_time, end_time),
            remove=True,
        ),
    )


def handle_dataset_selection(
    example_id: str | None,
    model_id: str,
) -> tuple[Any, ...]:
    """Load only preconfigured approved examples and their annotated word intervals."""
    if not example_id:
        return (None, *_video_change_outputs(None, model_id, None))
    example = DATASET_EXAMPLES.get(example_id)
    if example is None:
        return (
            None,
            *_video_change_outputs(
                None,
                model_id,
                None,
                error="This dataset example is not configured.",
            ),
        )

    required = (
        "video_path",
        "display_name",
        "arabic_ground_truth",
        "word_start_time",
        "word_end_time",
    )
    if any(key not in example for key in required):
        raise ValueError(f"Dataset example {example_id} is missing required metadata.")
    configured_path = Path(str(example["video_path"])).expanduser()
    path = (
        configured_path
        if configured_path.is_absolute()
        else config.REPOSITORY_DIR / configured_path
    )
    try:
        metadata = inspect_video(
            path,
            max_size_bytes=config.MAX_VIDEO_SIZE_BYTES,
            max_duration_seconds=config.MAX_VIDEO_DURATION_SECONDS,
        )
        start_time = float(example["word_start_time"])
        end_time = float(example["word_end_time"])
        validate_interval(start_time, end_time, metadata["duration_seconds"])
    except (VideoValidationError, TypeError, ValueError) as exc:
        return (
            None,
            *_video_change_outputs(
                None,
                model_id,
                None,
                error=f"Configured example could not be used: {exc}",
            ),
        )

    timing = {
        "start_time": start_time,
        "end_time": end_time,
        "timing_source": "annotated",
    }
    video_state = {
        "path": metadata["path"],
        "duration_seconds": metadata["duration_seconds"],
        "mode": MODE_DATASET,
        "start_time": start_time,
        "end_time": end_time,
        "container": metadata["container"],
        "video_codec": metadata["video_codec"],
        "example_id": example_id,
        "display_name": str(example["display_name"]),
        "arabic_ground_truth": str(example["arabic_ground_truth"]),
    }
    annotation = (
        '<div class="dataset-annotation" role="status">'
        f"<span>{html.escape(str(example['display_name']))}</span>"
        '<span lang="ar" dir="rtl">'
        f"{html.escape(str(example['arabic_ground_truth']))}</span>"
        '<span class="timing-values" dir="ltr">'
        f"{start_time:.3f} s — {end_time:.3f} s</span>"
        "</div>"
    )
    return (
        metadata["path"],
        *_video_change_outputs(
            video_state,
            model_id,
            timing,
            duration=metadata["duration_seconds"],
            interval=(start_time, end_time),
            source="annotated",
            mode=MODE_DATASET,
            remove=False,
            annotation=annotation,
        ),
    )


def _video_change_outputs(
    video_state: dict[str, object] | None,
    model_id: str,
    timing: dict[str, object] | None,
    *,
    duration: float | None = None,
    interval: tuple[float, float] | None = None,
    source: str = "automatic",
    mode: str = MODE_CUSTOM,
    error: str | None = None,
    remove: bool = False,
    can_remove: bool = False,
    annotation: str = "",
) -> tuple[Any, ...]:
    return (
        video_state,
        duration,
        timing,
        *_interval_updates(duration, interval),
        _duration_html(duration),
        _timing_feedback_html(interval, source if interval else None, duration=duration),
        empty_prediction_html(),
        _error_html(error, title="Video validation") if error else "",
        None,
        gr.update(
            value="Annotated" if mode == MODE_DATASET else "Automatic",
        ),
        gr.update(visible=False),
        gr.update(
            interactive=_can_predict(
                mode,
                video_state["path"] if video_state and mode == MODE_CUSTOM else None,
                video_state["path"] if video_state and mode == MODE_DATASET else None,
                model_id,
                timing,
                video_state,
            )
        ),
        gr.update(interactive=remove or can_remove),
        annotation,
    )


def change_input_mode(mode: str) -> tuple[Any, ...]:
    """Switch modes, clear old inputs, and invalidate all session prediction state."""
    is_dataset = mode == MODE_DATASET
    choices = (
        [("Annotated timestamps", "Annotated"), ("No timestamps", "Automatic"), ("Manual timestamps", "Manual")]
        if is_dataset
        else [("No timestamps", "Automatic"), ("Manual timestamps", "Manual")]
    )
    return (
        gr.update(visible=is_dataset),
        gr.update(visible=not is_dataset),
        gr.update(value=None),
        None,
        None,
        None,
        None,
        None,
        gr.update(choices=choices, value="Annotated" if is_dataset else "Automatic"),
        gr.update(visible=False),
        *_interval_updates(None, None),
        _duration_html(None),
        _timing_feedback_html(None, None),
        empty_prediction_html(),
        "",
        None,
        gr.update(interactive=False),
        gr.update(interactive=False),
        "",
    )


def change_model(
    model_id: str,
    mode: str,
    custom_video: object,
    dataset_video: object,
    timing: dict[str, object] | None,
    video_state: dict[str, object] | None,
) -> tuple[Any, ...]:
    """Update model information and discard results tied to the previous selection."""
    return (
        model_description(model_id),
        empty_prediction_html(),
        "",
        None,
        gr.update(
            interactive=_can_predict(
                mode,
                custom_video,
                dataset_video,
                model_id,
                timing,
                video_state,
            )
        ),
    )


def change_timing_source(
    source_label: str,
    duration: float | None,
    video_state: dict[str, object] | None,
    current_timing: dict[str, object] | None,
    mode: str,
    custom_video: object,
    dataset_video: object,
    model_id: str,
) -> tuple[Any, ...]:
    """Apply annotated, provisional automatic, or manual timing metadata."""
    visible_manual = source_label == "Manual"
    source = SOURCE_LABELS.get(source_label)
    interval = None
    timing = None
    error = None

    if duration is not None:
        if source == "automatic":
            interval = center_interval(float(duration))
        elif source == "annotated" and video_state:
            try:
                interval = (
                    float(video_state["start_time"]),
                    float(video_state["end_time"]),
                )
                validate_interval(interval[0], interval[1], float(duration))
            except (KeyError, TypeError, ValueError) as exc:
                error = f"Annotated timing is unavailable: {exc}"
                interval = None
        elif source == "manual":
            if current_timing and current_timing.get("timing_source") in {
                "annotated",
                "automatic",
                "manual",
            }:
                interval = (
                    float(current_timing["start_time"]),
                    float(current_timing["end_time"]),
                )
            else:
                interval = center_interval(float(duration))
            try:
                validate_interval(*interval, float(duration))
            except VideoValidationError:
                interval = center_interval(float(duration))
        if interval is not None and source:
            timing = {
                "start_time": interval[0],
                "end_time": interval[1],
                "timing_source": source,
            }

    return (
        gr.update(visible=visible_manual),
        *_interval_updates(duration, interval),
        timing,
        _timing_feedback_html(interval, source, duration=duration, message=error),
        empty_prediction_html(),
        _error_html(error, title="Word timing") if error else "",
        None,
        gr.update(
            interactive=_can_predict(
                mode,
                custom_video,
                dataset_video,
                model_id,
                timing,
                video_state,
            )
        ),
    )


def change_manual_start(
    start_value: float | None,
    end_value: float | None,
    duration: float | None,
    video_state: dict[str, object] | None,
    mode: str,
    custom_video: object,
    dataset_video: object,
    model_id: str,
) -> tuple[Any, ...]:
    return _manual_timing_outputs(
        start_value,
        end_value,
        duration,
        video_state,
        mode,
        custom_video,
        dataset_video,
        model_id,
    )


def change_manual_end(
    start_value: float | None,
    end_value: float | None,
    duration: float | None,
    video_state: dict[str, object] | None,
    mode: str,
    custom_video: object,
    dataset_video: object,
    model_id: str,
) -> tuple[Any, ...]:
    return _manual_timing_outputs(
        start_value,
        end_value,
        duration,
        video_state,
        mode,
        custom_video,
        dataset_video,
        model_id,
    )


def _manual_timing_outputs(
    start_value: float | None,
    end_value: float | None,
    duration: float | None,
    video_state: dict[str, object] | None,
    mode: str,
    custom_video: object,
    dataset_video: object,
    model_id: str,
) -> tuple[Any, ...]:
    interval = None
    timing = None
    error = None
    start_time = _to_float(start_value)
    end_time = _to_float(end_value)
    if duration is None or video_state is None:
        error = "Load a valid video before setting word timing."
    elif start_time is None or end_time is None:
        error = "Enter finite numeric start and end times."
    else:
        try:
            validate_interval(start_time, end_time, float(duration))
        except VideoValidationError as exc:
            error = str(exc)
        else:
            interval = (start_time, end_time)
            timing = {
                "start_time": start_time,
                "end_time": end_time,
                "timing_source": "manual",
            }

    control_interval = interval
    if control_interval is None and start_time is not None and end_time is not None:
        control_interval = (start_time, end_time)
    return (
        gr.update(visible=True),
        *_interval_updates(duration, control_interval),
        timing,
        _timing_feedback_html(
            interval,
            "manual" if interval else None,
            duration=duration,
            message=error,
        ),
        empty_prediction_html(),
        "",
        None,
        gr.update(
            interactive=_can_predict(
                mode,
                custom_video,
                dataset_video,
                model_id,
                timing,
                video_state,
            )
        ),
    )


def remove_custom_video(model_id: str) -> tuple[Any, ...]:
    """Clear the current custom recording without changing any source file on disk."""
    return (
        None,
        *_video_change_outputs(None, model_id, None),
    )


def reset_lip_reader() -> tuple[Any, ...]:
    """Reset session controls and results while retaining only application defaults."""
    choices = [("No timestamps", "Automatic"), ("Manual timestamps", "Manual")]
    updates = _interval_updates(None, None)
    return (
        MODE_CUSTOM,
        None,
        gr.update(visible=False),
        gr.update(visible=True),
        None,
        None,
        DEFAULT_MODEL_ID,
        model_description(DEFAULT_MODEL_ID),
        gr.update(choices=choices, value="Automatic"),
        gr.update(visible=False),
        None,
        None,
        None,
        None,
        *updates,
        _duration_html(None),
        _timing_feedback_html(None, None),
        empty_prediction_html(),
        "",
        gr.update(interactive=False),
        gr.update(interactive=False),
        "",
    )


def _to_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _active_video_path(mode: str, custom_video: object, dataset_video: object) -> str | None:
    active_value = custom_video if mode == MODE_CUSTOM else dataset_video
    return resolve_video_path(active_value)


def _render_processing(model_id: str) -> str:
    model_name = MODEL_REGISTRY[model_id]["display_name"]
    real = real_inference_status(MODEL_REGISTRY).get(model_id, {}).get("available", False)
    heading = "Reading lips" if real else "Preparing illustrative prediction"
    detail = (
        "mouth-region extraction (dlib) + PyTorch inference · first run loads the model"
        if real
        else "development simulation only"
    )
    return (
        '<section class="prediction-state processing-prediction" role="status" '
        'aria-live="polite">'
        '<span class="processing-spinner" aria-hidden="true"></span>'
        f"<h3>{heading}</h3>"
        f"<p>{html.escape(model_name)} · {detail}</p>"
        "</section>"
    )


PROTOCOL_TEXT = {
    "with_timestamps": "With timestamps: 29 frames (25 fps) centred on the word + true word boundary",
    "no_timestamps": "No timestamps: every 25 fps frame of the clip + average training word span",
    "no_timestamps_clip_centre": (
        "No timestamps, long clip: 29 frames centred on the clip + average-length span centred there "
        "(not evaluated; set Manual timestamps for a reliable result)"
    ),
}


def _protocol_html(result: dict[str, Any]) -> str:
    protocol = str(result.get("protocol", ""))
    text = PROTOCOL_TEXT.get(protocol, protocol)
    if not result.get("uses_boundary") and protocol.startswith("no_timestamps"):
        text = text.replace(" + average training word span", "").replace(
            " + average-length span centred there", "")
    if not result.get("uses_boundary") and protocol == "with_timestamps":
        text = text.replace(" + true word boundary", "")
    warn = ""
    if not result.get("protocol_evaluated", True):
        warn = (
            '<div class="unavailable-state" role="note" style="margin-top:8px;">'
            "<strong>Input outside the evaluated setting</strong>"
            "<span>The models were tested on LRW-AR clips of 1.16–1.28 s (29–32 frames at 25 fps) "
            "without timestamps, or with a word interval. Mark the word with Manual timestamps.</span></div>"
        )
    faces = int(result.get("faces_detected", 0))
    n_src = int(result.get("n_source_frames", 0))
    face_note = ""
    if n_src and faces < n_src:
        face_note = f" · face found in {faces}/{n_src} frames (others interpolated)"
    return (
        '<div class="result-detail"><span>Input protocol</span>'
        f"<strong>{html.escape(text)}</strong>"
        f'<span dir="ltr">{int(result.get("frames_used", 0))} frames fed · source '
        f'{float(result.get("source_fps", 0)):.2f} fps{html.escape(face_note)}</span></div>'
        f"{warn}"
    )


def _render_prediction(result: MockPrediction) -> str:
    model = MODEL_REGISTRY[result["model_id"]]
    top_rows = []
    for rank, prediction in enumerate(result["top_five"], start=1):
        probability = prediction["probability"]
        width = max(0.0, min(100.0, probability * 100.0))
        top_rows.append(
            '<div class="prediction-row'
            + (" prediction-row-top" if rank == 1 else "")
            + '">'
            '<div class="prediction-row-label">'
            f'<span class="prediction-rank">{rank:02d}</span>'
            f'<span class="prediction-word" lang="ar" dir="rtl">'
            f"{html.escape(prediction['arabic_word'])}</span>"
            f'<span class="prediction-translation">'
            f"{html.escape(prediction['english_translation'])}</span>"
            f'<span class="prediction-percent">{probability:.1%}</span>'
            "</div>"
            '<div class="prediction-track" role="progressbar" '
            f'aria-valuenow="{probability * 100:.1f}" aria-valuemin="0" '
            'aria-valuemax="100">'
            f'<span style="width:{width:.2f}%"></span>'
            "</div>"
            "</div>"
        )

    simulated_badge = ""
    if result["simulated"]:
        simulated_badge = (
            '<div class="simulation-banner" role="note">'
            '<span class="simulation-dot" aria-hidden="true"></span>'
            "<strong>Simulated prediction</strong>"
            "<span>Illustrative only · not derived from the uploaded video</span>"
            "</div>"
        )
        confidence_note = "illustrative confidence · not a correctness guarantee"
        runtime_note = "(simulated service)"
        top_heading = "Top five illustrative classes"
    else:
        device = html.escape(str(result.get("device", "cpu")))
        confidence_note = f"model softmax confidence · {device}"
        runtime_note = f"(real PyTorch inference · {device})"
        top_heading = "Top five predicted classes"

    preview_ref = result.get("mouth_preview_reference")
    if preview_ref and Path(str(preview_ref)).is_file():
        encoded = base64.b64encode(Path(str(preview_ref)).read_bytes()).decode("ascii")
        mouth_preview_html = (
            '<div style="padding:10px;text-align:center;">'
            f'<img src="data:image/gif;base64,{encoded}" '
            'alt="Extracted mouth-region crop sequence" '
            'style="max-width:220px;border-radius:8px;border:1px solid rgba(148,163,184,0.25);"/>'
            "</div>"
        )
    else:
        mouth_preview_html = (
            '<div class="mouth-preview-empty" role="status">'
            "Mouth preview is generated when real video preprocessing runs."
            "</div>"
        )

    return (
        '<section class="prediction-state result-prediction" aria-live="polite">'
        f"{simulated_badge}"
        '<div class="result-primary">'
        '<div class="result-overline">Predicted Arabic word</div>'
        f'<div class="result-arabic" lang="ar" dir="rtl">'
        f"{html.escape(result['predicted_arabic_word'])}</div>"
        f'<div class="result-translation">'
        f"{html.escape(result['english_translation'])}</div>"
        '<div class="result-confidence">'
        f'<strong>{result["confidence"]:.1%}</strong>'
        f"<span>{confidence_note}</span>"
        "</div>"
        "</div>"
        '<div class="result-detail-grid">'
        '<div class="result-detail"><span>Selected model</span>'
        f"<strong>{html.escape(model['model_id'])} · "
        f"{html.escape(model['display_name'])}</strong></div>"
        '<div class="result-detail"><span>Processing time</span>'
        f'<strong dir="ltr">{result["processing_time_seconds"] * 1000:.2f} ms '
        f"{runtime_note}</strong></div>"
        + ("" if result["simulated"] else _protocol_html(result))
        + (
            ""
            if result["simulated"] or not result.get("checkpoint_run_id")
            else '<div class="result-detail"><span>Checkpoint</span>'
            f'<strong dir="ltr">{html.escape(str(result["checkpoint_run_id"]))} · best.pt '
            f'(epoch {html.escape(str(result.get("checkpoint_epoch")))}, chosen on validation)</strong></div>'
        )
        + "</div>"
        f'<div class="top-five-heading"><h3>{top_heading}</h3>'
        "<span>Top-5 probabilities shown</span></div>"
        f'<div class="top-five-list">{"".join(top_rows)}</div>'
        '<details class="mouth-preview-details">'
        "<summary>Mouth-region preview</summary>"
        f"{mouth_preview_html}</details>"
        "</section>"
    )


def predict_word(
    mode: str,
    custom_video: object,
    dataset_video: object,
    model_id: str,
    timing: dict[str, object] | None,
    video_state: dict[str, object] | None,
):
    """Yield processing and result states: real inference when a checkpoint is ready, else the opt-in mock."""
    if not _can_predict(
        mode,
        custom_video,
        dataset_video,
        model_id,
        timing,
        video_state,
    ):
        yield (
            empty_prediction_html(),
            _error_html("A valid video, model, and word interval are required."),
            None,
            gr.update(interactive=False),
        )
        return

    video_path = (video_state or {}).get("path") or _active_video_path(mode, custom_video, dataset_video)
    if video_path is None:
        yield (
            empty_prediction_html(),
            _error_html("The selected video is no longer available."),
            None,
            gr.update(interactive=False),
        )
        return
    try:
        current_metadata = inspect_video(
            video_path,
            max_size_bytes=config.MAX_VIDEO_SIZE_BYTES,
            max_duration_seconds=config.MAX_VIDEO_DURATION_SECONDS,
        )
        validate_interval(
            float((timing or {})["start_time"]),
            float((timing or {})["end_time"]),
            current_metadata["duration_seconds"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        yield (
            empty_prediction_html(),
            _error_html(str(exc), title="Video or timing validation"),
            None,
            gr.update(interactive=False),
        )
        return

    yield (
        _render_processing(model_id),
        "",
        None,
        gr.update(interactive=False),
    )
    try:
        live = real_inference_status(MODEL_REGISTRY).get(model_id, {})
        if live.get("available"):
            result = run_real_inference(
                video_path,
                model_id,
                timing or {},
                MODEL_REGISTRY,
                create_preview=True,
            )
        elif config.SIMULATED_INFERENCE_ENABLED:
            result = run_mock_inference(
                video_path,
                model_id,
                timing or {},
                MODEL_REGISTRY,
                enabled=True,
            )
        else:
            reasons = "; ".join(live.get("reasons", [])) or "no verified Arabic checkpoint"
            raise RealInferenceUnavailable(
                f"Real inference is unavailable for {model_id}: {reasons}."
            )
    except (RealInferenceUnavailable, MockInferenceUnavailable, VideoValidationError, ValueError,
            FileNotFoundError) as exc:
        yield (
            empty_prediction_html(),
            _error_html(str(exc), title="Prediction unavailable"),
            None,
            gr.update(interactive=_can_predict(
                mode,
                custom_video,
                dataset_video,
                model_id,
                timing,
                video_state,
            )),
        )
        return

    yield (
        _render_prediction(result),
        "",
        result,
        gr.update(interactive=_can_predict(
            mode,
            custom_video,
            dataset_video,
            model_id,
            timing,
            video_state,
        )),
    )
