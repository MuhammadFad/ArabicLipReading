"""Phase 1 model comparison layout with configuration-only metadata."""
import gradio as gr


def build_comparison() -> None:
    """Render model configuration choices and an explicitly empty results state."""
    gr.Markdown("## Compare Models", elem_classes="section-title")
    gr.Markdown(
        "Compare experiment configurations side by side. Performance results are not "
        "loaded in this development preview.",
        elem_classes="section-description",
    )

    with gr.Column(elem_classes="shafah-panel"):
        gr.Markdown("### Experiment configurations")
        gr.Dataframe(
            headers=["Experiment", "Modality", "Initialization", "Boundary input"],
            datatype=["str", "str", "str", "str"],
            value=[
                ["E1", "Visual", "Random initialization", "No"],
                ["E2", "Visual", "English LRW video", "No"],
                ["E3", "Visual", "English LRW video + boundary", "Yes"],
                ["E4", "Audio", "English LRW audio + boundary", "Yes"],
                ["E5", "Visual", "E3 + E4 knowledge distillation", "Yes"],
            ],
            interactive=False,
            wrap=True,
            elem_id="model-configurations",
        )
        gr.Markdown(
            "Configuration metadata only — no accuracy or other performance values are shown.",
            elem_classes="availability-note",
        )

    with gr.Column(elem_classes="shafah-panel results-panel"):
        gr.Markdown("### Comparison results")
        gr.HTML(
            """
            <div class="empty-state compact-empty-state" role="status">
              <div class="empty-state-icon chart-icon" aria-hidden="true">
                <svg viewBox="0 0 40 40">
                  <path d="M8 31V9M8 31h25" fill="none" stroke="currentColor" stroke-width="1.8"
                        stroke-linecap="round"/>
                  <path d="m12 25 6-7 5 4 8-10" fill="none" stroke="currentColor" stroke-width="1.8"
                        stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
              </div>
              <h4>No comparison results</h4>
              <p>Model evaluation results are unavailable in Phase 1.</p>
            </div>
            """,
            elem_id="comparison-empty-state",
        )
