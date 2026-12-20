"""Phase 1 Arabic vocabulary explorer layout."""
import gradio as gr


def build_vocabulary() -> None:
    """Render an unavailable search field and an empty vocabulary area."""
    gr.Markdown("## Vocabulary", elem_classes="section-title")
    gr.Markdown(
        "Explore the supported Arabic word classes and their available descriptions. "
        "Vocabulary data is not connected in this phase.",
        elem_classes="section-description",
    )

    with gr.Column(elem_classes="shafah-panel vocabulary-panel"):
        gr.Textbox(
            label="Search vocabulary · unavailable in Phase 1",
            placeholder="Search Arabic words",
            interactive=False,
            elem_id="vocabulary-search",
        )
        gr.Dataframe(
            headers=["Class index", "Arabic word", "English translation"],
            datatype=["str", "str", "str"],
            value=[],
            interactive=False,
            wrap=True,
            elem_id="vocabulary-table",
        )
        gr.HTML(
            """
            <div class="empty-state compact-empty-state" role="status">
              <div class="empty-state-icon" aria-hidden="true">
                <svg viewBox="0 0 40 40">
                  <path d="M10 8h20a3 3 0 0 1 3 3v19a3 3 0 0 1-3 3H10a3 3 0 0 1-3-3V11a3 3 0 0 1 3-3Z"
                        fill="none" stroke="currentColor" stroke-width="1.7"/>
                  <path d="M13 15h14M13 21h14M13 27h9" fill="none" stroke="currentColor"
                        stroke-width="1.7" stroke-linecap="round"/>
                </svg>
              </div>
              <h4>No vocabulary loaded</h4>
              <p>The class list and translations will be connected in a later phase.</p>
              <span class="arabic-empty-label" lang="ar" dir="rtl">لم يتم تحميل المفردات</span>
            </div>
            """,
            elem_id="vocabulary-empty-state",
        )
