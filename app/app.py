"""Gradio Blocks entry point for the Shafah research application."""
import gradio as gr

from app import config
from app.components.comparison import build_comparison
from app.components.header import build_header
from app.components.lip_reader import build_lip_reader
from app.components.research import build_research
from app.components.vocabulary import build_vocabulary


def build_app() -> gr.Blocks:
    """Assemble the four-section interface without importing research or inference code."""
    with gr.Blocks(
        title=f"{config.APP_NAME} · {config.SUBTITLE}",
        elem_id="shafah-app",
    ) as demo:
        with gr.Column(elem_classes="shafah-shell"):
            build_header()
            gr.Markdown(
                '<div class="workspace-note">'
                '<span class="workspace-kicker">RESEARCH WORKSPACE</span>'
                "<span>Interface foundation · inference services not connected</span>"
                "</div>",
                elem_id="workspace-note",
            )

            with gr.Tabs(elem_id="shafah-navigation"):
                with gr.Tab("Lip Reader", id="lip-reader"):
                    build_lip_reader()
                with gr.Tab("Compare Models", id="compare-models"):
                    build_comparison()
                with gr.Tab("Research", id="research"):
                    build_research()
                with gr.Tab("Vocabulary", id="vocabulary"):
                    build_vocabulary()

            gr.Markdown(
                "Shafah · Arabic Visual Speech Recognition",
                elem_id="app-footer",
            )

    return demo


def main() -> None:
    """Launch the local development interface without creating a public share link."""
    build_app().launch(
        server_name=config.SERVER_NAME,
        server_port=config.SERVER_PORT,
        share=config.SHARE,
        inbrowser=False,
        css=config.STYLESHEET_PATH.read_text(encoding="utf-8"),
        theme=gr.themes.Base(
            primary_hue="sky",
            secondary_hue="indigo",
            neutral_hue="slate",
            font=[
                gr.themes.GoogleFont("Inter", weights=(400, 500, 600, 700)),
                gr.themes.GoogleFont(
                    "Noto Naskh Arabic",
                    weights=(400, 500, 600),
                ),
                "Segoe UI",
                "sans-serif",
            ],
            font_mono=[
                gr.themes.GoogleFont("JetBrains Mono"),
                "Cascadia Code",
                "monospace",
            ],
        ),
    )


if __name__ == "__main__":
    main()
