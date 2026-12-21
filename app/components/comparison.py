"""Model comparison interface: real inference for every model with a trained checkpoint."""
from typing import TYPE_CHECKING

import gradio as gr

from app import config
from app.components import comparison_callbacks as callbacks

if TYPE_CHECKING:
    from app.components.lip_reader import VideoInputContext


_CONFIGURATION_ROWS = [
    ["E_Baseline", "Visual", "Published visual-only baseline", "No"],
    ["E1", "Visual", "Random initialization", "No"],
    ["E2", "Visual", "English LRW video", "No"],
    ["E3", "Visual", "English LRW video + boundary", "Yes"],
    ["E4", "Audio", "English LRW audio + boundary", "Yes"],
    ["E5", "Visual", "E3 + E4 knowledge distillation", "Yes"],
    ["E3_C4", "Visual", "E3 + boundary augmentation + time shift (C4)", "Yes"],
    ["E5b", "Visual", "E3 + C4 + E4 knowledge distillation", "Yes"],
    ["E2_C28", "Visual", "E2 + time shift", "No"],
]


def build_comparison(video_input: "VideoInputContext") -> None:
    """Render model selection, shared-input status, and session-local results."""
    gr.Markdown("## Compare Models", elem_classes="section-title")
    gr.Markdown(
        "Run one Lip Reader video (and its timing choice) through several trained visual models. "
        "Each model gets exactly the input it was evaluated with; mouth crops are computed once per video.",
        elem_classes="section-description",
    )

    with gr.Column(elem_classes="shafah-panel comparison-controls"):
        gr.Markdown("### Shared video and model selection")
        input_summary = gr.HTML(
            value=callbacks.update_input_summary(None, None, None),
            elem_id="comparison-input-summary",
        )
        model_choices = [
            (
                f"{model_id} · {callbacks.MODEL_REGISTRY[model_id]['display_name']}",
                model_id,
            )
            for model_id in callbacks.MODEL_IDS
        ]
        selected_models = gr.CheckboxGroup(
            choices=model_choices,
            value=(
                callbacks.DEFAULT_MODELS
                if config.DEVELOPMENT_MODE
                else []
            ),
            label="Visual models",
            info="E4 is an audio teacher and is not offered for visual comparison.",
            elem_id="comparison-model-selection",
            elem_classes="comparison-model-selection",
        )
        _live = callbacks.real_inference_status(callbacks.MODEL_REGISTRY)
        _n_real = sum(1 for v in _live.values() if v.get("available"))
        if _n_real:
            gr.HTML(
                '<div class="simulation-notice" role="note">'
                f"<strong>Real PyTorch inference · {_n_real}/{len(_live)} models ready.</strong> "
                "Agreement between models is descriptive, not a correctness check."
                "</div>"
            )
        else:
            gr.HTML(
                '<div class="simulation-notice" role="note">'
                "<strong>Development simulation only.</strong> Results are deterministic "
                "UI examples and are not derived from video content or research findings."
                "</div>"
            )
        with gr.Row(elem_classes="comparison-actions"):
            compare_button = gr.Button(
                "Compare Models",
                variant="primary",
                elem_id="compare-models-button",
            )
            reset_button = gr.Button(
                "Reset",
                variant="secondary",
                elem_id="comparison-reset-button",
            )
        comparison_error = gr.HTML(
            value="",
            elem_id="comparison-error",
            elem_classes="comparison-error-container",
        )

    comparison_state = gr.State(None)
    with gr.Column(elem_classes="shafah-panel results-panel"):
        gr.Markdown("### Comparison results")
        comparison_output = gr.HTML(
            value=callbacks.empty_comparison_html(),
            elem_id="comparison-results",
        )

    with gr.Accordion(
        "Technical details · experiment configurations",
        open=False,
        elem_id="comparison-technical-details",
    ):
        gr.Dataframe(
            headers=[
                "Experiment",
                "Modality",
                "Initialization",
                "Boundary input",
            ],
            datatype=["str", "str", "str", "str"],
            value=_CONFIGURATION_ROWS,
            interactive=False,
            wrap=True,
            elem_id="model-configurations",
        )
        gr.Markdown(
            "Configuration metadata only. E4 is retained here as the audio teacher "
            "in the experiment setup; it is not available in the visual model selector.",
            elem_classes="availability-note",
        )

    compare_event = compare_button.click(
        fn=callbacks.compare_models,
        inputs=[
            video_input.mode,
            video_input.custom_video,
            video_input.dataset_video,
            video_input.video_state,
            video_input.timing_state,
            selected_models,
        ],
        outputs=[
            comparison_output,
            comparison_error,
            comparison_state,
        ],
        show_progress="hidden",
    )

    invalidation_inputs = [
        video_input.mode,
        video_input.video_state,
        video_input.timing_state,
    ]
    invalidation_outputs = [
        comparison_output,
        comparison_error,
        comparison_state,
        input_summary,
    ]

    for component in (
        video_input.mode,
        video_input.custom_video,
        video_input.dataset_video,
        video_input.video_state,
        video_input.timing_state,
    ):
        component.change(
            fn=callbacks.update_from_shared_input,
            inputs=invalidation_inputs,
            outputs=invalidation_outputs,
            cancels=[compare_event],
            show_progress="hidden",
        )

    selected_models.change(
        fn=callbacks.update_from_shared_input,
        inputs=invalidation_inputs,
        outputs=invalidation_outputs,
        cancels=[compare_event],
        show_progress="hidden",
    )
    reset_button.click(
        fn=callbacks.reset_comparison,
        outputs=[
            selected_models,
            comparison_output,
            comparison_error,
            comparison_state,
        ],
        cancels=[compare_event],
        show_progress="hidden",
    )
