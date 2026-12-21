"""Functional video input and development-only Lip Reader interface."""
from dataclasses import dataclass

import gradio as gr

from app import config
from app.components import lip_reader_callbacks as callbacks


_VIDEO_CHANGE_OUTPUTS = [
    "video_state",
    "duration_state",
    "timing_state",
    "start_slider",
    "start_number",
    "end_slider",
    "end_number",
    "duration_readout",
    "timing_feedback",
    "prediction_content",
    "prediction_error",
    "prediction_state",
    "timing_source",
    "manual_timing_group",
    "predict_button",
    "remove_video_button",
    "dataset_annotation",
]

_TIMING_OUTPUTS = [
    "manual_timing_group",
    "start_slider",
    "start_number",
    "end_slider",
    "end_number",
    "timing_state",
    "timing_feedback",
    "prediction_content",
    "prediction_error",
    "prediction_state",
    "predict_button",
]


@dataclass(frozen=True)
class VideoInputContext:
    """Shared session components consumed by the model comparison interface."""

    mode: gr.Radio
    custom_video: gr.Video
    dataset_video: gr.Video
    video_state: gr.State
    duration_state: gr.State
    timing_state: gr.State


def build_lip_reader() -> VideoInputContext:
    """Render the Lip Reader workflow and wire session-local interactions."""
    examples = tuple(callbacks.DATASET_EXAMPLES.values())
    example_choices = [
        (str(example["display_name"]), str(example["example_id"]))
        for example in examples
    ]
    example_controls_visible = bool(examples)
    model_choices = [
        (f"{model_id} · {metadata['display_name']}", model_id)
        for model_id, metadata in callbacks.MODEL_REGISTRY.items()
    ]

    video_state = gr.State(None)
    duration_state = gr.State(None)
    timing_state = gr.State(None)
    prediction_state = gr.State(None)

    with gr.Row(elem_id="lip-reader-layout", elem_classes="two-column-grid"):
        with gr.Column(elem_classes="shafah-panel video-input-panel"):
            gr.Markdown("### Video input", elem_classes="panel-heading")
            gr.Markdown(
                "Use one supported Arabic word per short clip. Face the camera and "
                "keep your mouth clearly visible; recordings around 1–3 seconds are recommended.",
                elem_classes="panel-description",
            )

            mode = gr.Radio(
                choices=[
                    (callbacks.MODE_CUSTOM, callbacks.MODE_CUSTOM),
                    (callbacks.MODE_DATASET, callbacks.MODE_DATASET),
                ],
                value=callbacks.MODE_CUSTOM,
                label="Input mode",
                elem_id="lip-reader-mode",
                elem_classes="mode-selector",
            )

            with gr.Group(
                visible=False,
                elem_classes="dataset-mode-group",
            ) as dataset_mode_group:
                if example_controls_visible:
                    gr.Markdown(
                        "Select an approved example with its annotated word interval.",
                        elem_classes="panel-description",
                    )
                else:
                    gr.HTML(
                        '<div class="unavailable-state" role="status">'
                        "<strong>No dataset examples configured</strong>"
                        "<span>Approved example videos and annotations will appear here "
                        "when they are available.</span></div>",
                        elem_id="dataset-unavailable-state",
                    )
                dataset_example = gr.Dropdown(
                    choices=example_choices,
                    value=None,
                    label="Curated example",
                    interactive=example_controls_visible,
                    visible=example_controls_visible,
                    elem_id="dataset-example-selector",
                )
                dataset_annotation = gr.HTML(
                    value="",
                    visible=example_controls_visible,
                    elem_id="dataset-annotation",
                )
                dataset_video = gr.Video(
                    value=None,
                    sources=[],
                    label="Dataset example preview",
                    interactive=False,
                    visible=example_controls_visible,
                    height=260,
                    elem_id="dataset-video-preview",
                )

            with gr.Group(elem_classes="custom-mode-group") as custom_mode_group:
                custom_video = gr.Video(
                    value=None,
                    sources=["upload", "webcam"],
                    label="Drop a video here or record with webcam",
                    interactive=True,
                    elem_id="custom-video-input",
                )
                gr.Markdown(
                    "**Upload** a file, or press **Webcam** under the box → *Click to Access Webcam* → "
                    "**Record**, say one word from the vocabulary, then **Stop**. "
                    f"MP4, MOV or WebM · up to {config.MAX_VIDEO_SIZE_MB} MB and "
                    f"{config.MAX_VIDEO_DURATION_SECONDS:g} s; about 1–2 s per word works best. "
                    "Webcam recordings are converted to 25 fps MP4; audio is not used. "
                    "Player toolbar: ✂ trim the clip · ↺ undo the trim · ✕ remove the video.",
                    elem_classes="input-guidance",
                )
                with gr.Row(elem_classes="video-actions"):
                    remove_video_button = gr.Button(
                        "Remove video",
                        interactive=False,
                        elem_id="remove-video-button",
                        elem_classes="secondary-action",
                    )

            gr.Markdown("### Model", elem_classes="subsection-heading")
            model_selector = gr.Dropdown(
                choices=model_choices,
                value=callbacks.DEFAULT_MODEL_ID,
                label="Visual model",
                interactive=True,
                elem_id="lip-reader-model",
            )
            with gr.Accordion("Model details & logged results", open=False, elem_id="model-details"):
                model_summary = gr.Markdown(
                    callbacks.model_description(callbacks.DEFAULT_MODEL_ID),
                    elem_id="lip-reader-model-summary",
                    elem_classes="model-summary",
                )
            _any_real_ready = any(
                s.get("available")
                for s in callbacks.real_inference_status(callbacks.MODEL_REGISTRY).values()
            )
            if _any_real_ready:
                gr.HTML(
                    '<div class="simulation-availability" role="note">'
                    "<strong>Real PyTorch inference enabled</strong>"
                    "<span>Verified Arabic-trained checkpoints are connected.</span></div>",
                    elem_id="simulation-availability",
                )
            elif config.SIMULATED_INFERENCE_ENABLED:
                gr.HTML(
                    '<div class="simulation-availability" role="note">'
                    "<strong>Development simulation enabled</strong>"
                    "<span>No Arabic-trained checkpoint is verified. Results are "
                    "illustrative and are not derived from video content.</span></div>",
                    elem_id="simulation-availability",
                )
            else:
                gr.HTML(
                    '<div class="unavailable-state" role="status">'
                    "<strong>Inference unavailable</strong>"
                    "<span>Simulation is disabled and no real Arabic inference service "
                    "or checkpoint is connected.</span></div>",
                    elem_id="simulation-availability",
                )

            with gr.Accordion(
                "Word timing (optional)",
                open=True,
                elem_id="word-timing-accordion",
            ):
                timing_source = gr.Radio(
                    choices=[
                        ("No timestamps", "Automatic"),
                        ("Manual timestamps", "Manual"),
                    ],
                    value="Automatic",
                    label="Timing source",
                    elem_id="timing-source",
                )
                duration_readout = gr.HTML(
                    '<span class="duration-readout">Video duration: —</span>',
                    elem_id="video-duration-readout",
                )
                with gr.Group(
                    visible=False,
                    elem_classes="manual-timing-group",
                ) as manual_timing_group:
                    gr.Markdown(
                        "Pause or scrub the video player above at the exact frame, then click "
                        "**Set Start** or **Set End** to place the flag at that timestamp.",
                        elem_classes="timing-caption",
                    )
                    with gr.Row(elem_classes="timing-control-row"):
                        with gr.Column(elem_classes="timing-control"):
                            start_slider = gr.Slider(
                                minimum=0,
                                maximum=config.MAX_VIDEO_DURATION_SECONDS,
                                value=0,
                                step=0.01,
                                precision=3,
                                label="Word start",
                                interactive=False,
                                elem_id="word-start-slider",
                            )
                            start_number = gr.Number(
                                value=0,
                                minimum=0,
                                maximum=config.MAX_VIDEO_DURATION_SECONDS,
                                step=0.01,
                                precision=3,
                                label="Start time (s)",
                                interactive=False,
                                elem_id="word-start-number",
                            )
                            with gr.Row():
                                set_start_btn = gr.Button(
                                    "Set Start from video",
                                    size="sm",
                                    variant="secondary",
                                    elem_id="set-start-from-video",
                                )
                                seek_start_btn = gr.Button(
                                    "Jump to Start",
                                    size="sm",
                                    variant="secondary",
                                    elem_id="seek-start-video",
                                )
                        with gr.Column(elem_classes="timing-control"):
                            end_slider = gr.Slider(
                                minimum=0,
                                maximum=config.MAX_VIDEO_DURATION_SECONDS,
                                value=0,
                                step=0.01,
                                precision=3,
                                label="Word end",
                                interactive=False,
                                elem_id="word-end-slider",
                            )
                            end_number = gr.Number(
                                value=0,
                                minimum=0,
                                maximum=config.MAX_VIDEO_DURATION_SECONDS,
                                step=0.01,
                                precision=3,
                                label="End time (s)",
                                interactive=False,
                                elem_id="word-end-number",
                            )
                            with gr.Row():
                                set_end_btn = gr.Button(
                                    "Set End from video",
                                    size="sm",
                                    variant="secondary",
                                    elem_id="set-end-from-video",
                                )
                                seek_end_btn = gr.Button(
                                    "Jump to End",
                                    size="sm",
                                    variant="secondary",
                                    elem_id="seek-end-video",
                                )
                    gr.Markdown(
                        "The selected interval is timing metadata only; the uploaded video "
                        "is not trimmed, overwritten, or modified.",
                        elem_classes="timing-caption",
                    )
                timing_feedback = gr.HTML(
                    callbacks._timing_feedback_html(None, None),
                    elem_id="timing-feedback",
                )


        with gr.Column(elem_classes="shafah-panel prediction-panel"):
            gr.Markdown("### Prediction", elem_classes="panel-heading")
            gr.Markdown(
                "1 · Upload a video or record one with the webcam (left).  \n"
                "2 · Optional: choose **Manual timestamps** and mark the word.  \n"
                "3 · Press **Predict Word**.",
                elem_classes="panel-description steps-guide",
            )
            with gr.Row(elem_classes="primary-actions"):
                predict_button = gr.Button(
                    "Predict Word",
                    variant="primary",
                    interactive=False,
                    elem_id="predict-word-button",
                )
                reset_button = gr.Button(
                    "Reset",
                    interactive=True,
                    elem_id="reset-lip-reader-button",
                    elem_classes="secondary-action",
                )
            prediction_content = gr.HTML(
                callbacks.empty_prediction_html(),
                elem_id="prediction-content",
            )
            prediction_error = gr.HTML(
                value="",
                elem_id="prediction-error",
            )

    predict_event = predict_button.click(
        fn=callbacks.predict_word,
        inputs=[
            mode,
            custom_video,
            dataset_video,
            model_selector,
            timing_state,
            video_state,
        ],
        outputs=[
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        queue=True,
        trigger_mode="once",
        concurrency_limit=1,
        show_progress="hidden",
    )

    mode.input(
        fn=callbacks.change_input_mode,
        inputs=[mode],
        outputs=[
            dataset_mode_group,
            custom_mode_group,
            dataset_example,
            dataset_video,
            custom_video,
            video_state,
            duration_state,
            timing_state,
            timing_source,
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            duration_readout,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
            remove_video_button,
            dataset_annotation,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    # `change` (not `input`): Gradio's `input` does not fire for webcam recordings or the built-in trim tool.
    custom_video.change(
        fn=callbacks.handle_custom_video_change,
        inputs=[custom_video, model_selector],
        outputs=[
            custom_video,
            video_state,
            duration_state,
            timing_state,
            start_slider,
            start_number,
            end_slider,
            end_number,
            duration_readout,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            timing_source,
            manual_timing_group,
            predict_button,
            remove_video_button,
            dataset_annotation,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    dataset_example.input(
        fn=callbacks.handle_dataset_selection,
        inputs=[dataset_example, model_selector],
        outputs=[
            dataset_video,
            video_state,
            duration_state,
            timing_state,
            start_slider,
            start_number,
            end_slider,
            end_number,
            duration_readout,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            timing_source,
            manual_timing_group,
            predict_button,
            remove_video_button,
            dataset_annotation,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    model_selector.input(
        fn=callbacks.change_model,
        inputs=[
            model_selector,
            mode,
            custom_video,
            dataset_video,
            timing_state,
            video_state,
        ],
        outputs=[
            model_summary,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    timing_source.input(
        fn=callbacks.change_timing_source,
        inputs=[
            timing_source,
            duration_state,
            video_state,
            timing_state,
            mode,
            custom_video,
            dataset_video,
            model_selector,
        ],
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    timing_inputs = [
        start_slider,
        end_slider,
        duration_state,
        video_state,
        mode,
        custom_video,
        dataset_video,
        model_selector,
    ]
    start_slider.input(
        fn=callbacks.change_manual_start,
        inputs=timing_inputs,
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )
    start_number.input(
        fn=callbacks.change_manual_start,
        inputs=[
            start_number,
            end_slider,
            duration_state,
            video_state,
            mode,
            custom_video,
            dataset_video,
            model_selector,
        ],
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )
    end_slider.input(
        fn=callbacks.change_manual_end,
        inputs=[
            start_slider,
            end_slider,
            duration_state,
            video_state,
            mode,
            custom_video,
            dataset_video,
            model_selector,
        ],
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )
    end_number.input(
        fn=callbacks.change_manual_end,
        inputs=[
            start_slider,
            end_number,
            duration_state,
            video_state,
            mode,
            custom_video,
            dataset_video,
            model_selector,
        ],
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    _read_video_time_js = """
    (curVal, otherVal, duration, videoState, mode, customVideo, datasetVideo, modelId) => {
      const containerId = mode === "Dataset Demo" ? "dataset-video-preview" : "custom-video-input";
      const vid = document.querySelector(`#${containerId} video`);
      if (vid && Number.isFinite(vid.currentTime)) {
        return [Number(vid.currentTime.toFixed(3)), otherVal, duration, videoState, mode, customVideo, datasetVideo, modelId];
      }
      return [curVal, otherVal, duration, videoState, mode, customVideo, datasetVideo, modelId];
    }
    """
    _read_video_end_js = """
    (startVal, curEnd, duration, videoState, mode, customVideo, datasetVideo, modelId) => {
      const containerId = mode === "Dataset Demo" ? "dataset-video-preview" : "custom-video-input";
      const vid = document.querySelector(`#${containerId} video`);
      if (vid && Number.isFinite(vid.currentTime)) {
        return [startVal, Number(vid.currentTime.toFixed(3)), duration, videoState, mode, customVideo, datasetVideo, modelId];
      }
      return [startVal, curEnd, duration, videoState, mode, customVideo, datasetVideo, modelId];
    }
    """
    _seek_video_js = """
    (targetTime, mode) => {
      const containerId = mode === "Dataset Demo" ? "dataset-video-preview" : "custom-video-input";
      const vid = document.querySelector(`#${containerId} video`);
      if (vid && Number.isFinite(Number(targetTime))) {
        vid.pause();
        vid.currentTime = Math.max(0, Number(targetTime));
      }
      return [];
    }
    """

    set_start_btn.click(
        fn=callbacks.change_manual_start,
        inputs=[
            start_slider,
            end_slider,
            duration_state,
            video_state,
            mode,
            custom_video,
            dataset_video,
            model_selector,
        ],
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        js=_read_video_time_js,
        cancels=[predict_event],
        show_progress="hidden",
    )
    set_end_btn.click(
        fn=callbacks.change_manual_end,
        inputs=[
            start_slider,
            end_slider,
            duration_state,
            video_state,
            mode,
            custom_video,
            dataset_video,
            model_selector,
        ],
        outputs=[
            manual_timing_group,
            start_slider,
            start_number,
            end_slider,
            end_number,
            timing_state,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            predict_button,
        ],
        js=_read_video_end_js,
        cancels=[predict_event],
        show_progress="hidden",
    )
    seek_start_btn.click(
        fn=None,
        inputs=[start_slider, mode],
        outputs=[],
        js=_seek_video_js,
    )
    seek_end_btn.click(
        fn=None,
        inputs=[end_slider, mode],
        outputs=[],
        js=_seek_video_js,
    )

    remove_video_button.click(
        fn=callbacks.remove_custom_video,
        inputs=[model_selector],
        outputs=[
            custom_video,
            video_state,
            duration_state,
            timing_state,
            start_slider,
            start_number,
            end_slider,
            end_number,
            duration_readout,
            timing_feedback,
            prediction_content,
            prediction_error,
            prediction_state,
            timing_source,
            manual_timing_group,
            predict_button,
            remove_video_button,
            dataset_annotation,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    reset_button.click(
        fn=callbacks.reset_lip_reader,
        outputs=[
            mode,
            dataset_example,
            dataset_mode_group,
            custom_mode_group,
            dataset_video,
            custom_video,
            model_selector,
            model_summary,
            timing_source,
            manual_timing_group,
            video_state,
            duration_state,
            timing_state,
            prediction_state,
            start_slider,
            start_number,
            end_slider,
            end_number,
            duration_readout,
            timing_feedback,
            prediction_content,
            prediction_error,
            predict_button,
            remove_video_button,
            dataset_annotation,
        ],
        cancels=[predict_event],
        show_progress="hidden",
    )

    return VideoInputContext(
        mode=mode,
        custom_video=custom_video,
        dataset_video=dataset_video,
        video_state=video_state,
        duration_state=duration_state,
        timing_state=timing_state,
    )
