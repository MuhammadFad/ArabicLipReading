"""Phase 1 layout for the lip-reading workspace."""
import gradio as gr


def build_lip_reader() -> None:
    """Render disabled input controls and the empty prediction state."""
    with gr.Row(elem_id="lip-reader-layout", elem_classes="two-column-grid"):
        with gr.Column(elem_classes="shafah-panel"):
            gr.Markdown("### Video input", elem_classes="panel-heading")
            gr.Markdown(
                "Choose an input mode. Video upload is unavailable in this development phase.",
                elem_classes="panel-description",
            )
            with gr.Row(elem_classes="mode-options"):
                gr.Button(
                    "Dataset Demo",
                    interactive=False,
                    elem_classes=["mode-option", "mode-option-selected"],
                )
                gr.Button(
                    "Custom Recording",
                    interactive=False,
                    elem_classes="mode-option",
                )
            gr.Video(
                label="Video clip · unavailable in Phase 1",
                sources=["upload"],
                interactive=False,
                elem_id="lip-reader-video",
            )
            gr.Markdown(
                "Inference controls will be connected in a later phase.",
                elem_classes="availability-note",
            )
            gr.Button(
                "Run lip reading",
                variant="primary",
                interactive=False,
                elem_id="run-inference-button",
            )

        with gr.Column(elem_classes="shafah-panel prediction-panel"):
            gr.Markdown("### Prediction", elem_classes="panel-heading")
            gr.Markdown(
                "Word-level output from the selected visual speech model.",
                elem_classes="panel-description",
            )
            gr.HTML(
                """
                <div class="empty-state" role="status" aria-live="polite">
                  <div class="empty-state-icon" aria-hidden="true">
                    <svg viewBox="0 0 40 40">
                      <path d="M8 9h24a3 3 0 0 1 3 3v15a3 3 0 0 1-3 3H18l-7 5v-5H8a3 3 0 0 1-3-3V12a3 3 0 0 1 3-3Z"
                            fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>
                      <path d="M13 20c2.4-2.8 4.7-4.2 7-4.2s4.6 1.4 7 4.2c-2.4 2.8-4.7 4.2-7 4.2s-4.6-1.4-7-4.2Z"
                            fill="none" stroke="currentColor" stroke-width="1.7"/>
                    </svg>
                  </div>
                  <h4>No prediction yet</h4>
                  <p>Prediction output will appear here when inference is available.</p>
                </div>
                """,
                elem_id="prediction-empty-state",
            )
            gr.Markdown(
                '<div class="arabic-preview" lang="ar" dir="rtl">'
                "<span>مساحة عرض الكلمة العربية</span>"
                "</div>",
                elem_id="arabic-prediction-preview",
            )
