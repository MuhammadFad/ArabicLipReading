"""Phase 1 research dashboard layout with empty chart and metric areas."""
import gradio as gr


def build_research() -> None:
    """Render reserved dashboard panels without reading or inventing results."""
    gr.Markdown("## Research", elem_classes="section-title")
    gr.Markdown(
        "A research dashboard for experimental results, evaluation metrics, and "
        "training curves. No reports are loaded in this phase.",
        elem_classes="section-description",
    )

    with gr.Row(elem_id="research-metrics", elem_classes="metric-grid"):
        for label in ("Top-1 accuracy", "Top-5 accuracy", "Macro F1"):
            with gr.Column(elem_classes="shafah-panel metric-card"):
                gr.Markdown(label, elem_classes="metric-label")
                gr.Markdown("—", elem_classes="metric-value")
                gr.Markdown("No results loaded", elem_classes="metric-caption")

    with gr.Row(elem_id="research-charts", elem_classes="two-column-grid"):
        for title, description in (
            ("Validation curves", "Reserved for experiment-by-epoch charts."),
            ("Evaluation overview", "Reserved for research result visualizations."),
        ):
            with gr.Column(elem_classes="shafah-panel chart-panel"):
                gr.Markdown(f"### {title}", elem_classes="panel-heading")
                gr.HTML(
                    f"""
                    <div class="chart-placeholder" role="status">
                      <div class="chart-placeholder-mark" aria-hidden="true">
                        <svg viewBox="0 0 48 36">
                          <path d="M5 4v27h39" fill="none" stroke="currentColor" stroke-width="1.6"
                                stroke-linecap="round"/>
                          <path d="m11 24 8-8 7 5 12-13" fill="none" stroke="currentColor"
                                stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                      </div>
                      <p>{description}</p>
                      <span>No chart data loaded</span>
                    </div>
                    """,
                    elem_classes="chart-placeholder-host",
                )
