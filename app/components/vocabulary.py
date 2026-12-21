"""Interactive searchable Arabic vocabulary explorer component."""
import gradio as gr

from app.services.vocabulary import (
    load_vocabulary,
    search_vocabulary,
    vocabulary_rows,
)


def _filter_vocabulary(query: str) -> tuple[list[list[object]], str]:
    total = len(load_vocabulary())
    matches = search_vocabulary(query)
    status = (
        f"Showing **{len(matches)}** of **{total}** classes "
        "(exact `sorted_labels.txt` training order, indices 0–99)."
    )
    return vocabulary_rows(matches), status


def build_vocabulary() -> None:
    """Render the searchable 100-word Arabic vocabulary explorer."""
    all_entries = load_vocabulary()
    gr.Markdown("## Vocabulary", elem_classes="section-title")
    gr.Markdown(
        "Explore all **100 Arabic word classes** used by Shafah in the exact "
        "training order from `sorted_labels.txt` (indices 0–99). Search by Arabic, "
        "vocalised form, transliteration, English translation, or class index.",
        elem_classes="section-description",
    )

    with gr.Column(elem_classes="shafah-panel vocabulary-panel"):
        with gr.Row():
            search_box = gr.Textbox(
                label="Search vocabulary",
                placeholder="Try: سلام, salam, peace, 24, الحكومة, Al Jazeera...",
                interactive=True,
                scale=4,
                elem_id="vocabulary-search",
            )
            clear_button = gr.Button(
                "Clear",
                variant="secondary",
                scale=1,
                elem_id="vocabulary-clear",
            )
        count_status = gr.Markdown(
            f"Showing **{len(all_entries)}** of **{len(all_entries)}** classes "
            "(exact `sorted_labels.txt` training order, indices 0–99).",
            elem_id="vocabulary-count",
        )
        table = gr.Dataframe(
            headers=[
                "Class index",
                "Arabic",
                "Vocalised",
                "Transliteration",
                "English translation",
            ],
            datatype=["number", "str", "str", "str", "str"],
            value=vocabulary_rows(all_entries),
            interactive=False,
            wrap=True,
            max_height=540,
            elem_id="vocabulary-table",
        )

    search_box.change(
        fn=_filter_vocabulary,
        inputs=[search_box],
        outputs=[table, count_status],
        api_name=False,
    )
    search_box.submit(
        fn=_filter_vocabulary,
        inputs=[search_box],
        outputs=[table, count_status],
        api_name=False,
    )
    clear_button.click(
        fn=lambda: ("", vocabulary_rows(all_entries), _filter_vocabulary("")[1]),
        inputs=[],
        outputs=[search_box, table, count_status],
        api_name=False,
    )
