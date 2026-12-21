"""Gradio Blocks entry point for the Shafah research application."""
import gradio as gr

import app.services.inference  # noqa: F401  (loads torch before cv2/dlib; see that module)
from app import config
from app.components.comparison import build_comparison
from app.components.header import build_header
from app.components.lip_reader import build_lip_reader
from app.components.research import build_research
from app.components.vocabulary import build_vocabulary


def build_app() -> gr.Blocks:
    """Assemble the four-section interface without importing training dependencies."""
    with gr.Blocks(
        title=f"{config.APP_NAME} · {config.SUBTITLE}",
        fill_width=True,
        delete_cache=(
            config.CACHE_CLEANUP_INTERVAL_SECONDS,
            config.CACHE_FILE_MAX_AGE_SECONDS,
        ),
    ) as demo:
        with gr.Column(elem_classes="shafah-shell"):
            build_header()
            with gr.Tabs(elem_id="shafah-navigation"):
                with gr.Tab("Lip Reader", id="lip-reader"):
                    video_input = build_lip_reader()
                with gr.Tab("Compare Models", id="compare-models"):
                    build_comparison(video_input)
                with gr.Tab("Research", id="research"):
                    build_research()
                with gr.Tab("Vocabulary", id="vocabulary"):
                    build_vocabulary()

    return demo


# The stylesheet is a dark design; Gradio renders its own controls in the browser's light/dark preference, which
# left light controls with dark-theme text colours (unreadable). Always load the dark theme.
FORCE_DARK_JS = """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.replace(url.href);
  }
  document.body.classList.add('dark');
}
"""


def main() -> None:
    """Launch locally without creating a public share link."""
    build_app().launch(
        server_name=config.SERVER_NAME,
        server_port=config.SERVER_PORT,
        share=config.SHARE,
        inbrowser=False,
        max_file_size=f"{config.MAX_VIDEO_SIZE_MB}mb",
        footer_links=[],
        run_history=False,
        css=config.STYLESHEET_PATH.read_text(encoding="utf-8"),
        js=FORCE_DARK_JS,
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
