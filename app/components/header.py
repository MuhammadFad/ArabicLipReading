"""Compact application branding and development status header."""
import gradio as gr

from app import config


def build_header() -> gr.HTML:
    """Render the brand mark, bilingual identity, and development indicator."""
    development_status = (
        "Development preview" if config.DEVELOPMENT_MODE else "Research demonstration"
    )
    markup = f"""
    <header class="shafah-header-content">
      <div class="brand-lockup">
        <div class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 48 48" role="presentation">
            <path d="M9 10.5h30a4 4 0 0 1 4 4v17a4 4 0 0 1-4 4H24l-10 7v-7H9a4 4 0 0 1-4-4v-17a4 4 0 0 1 4-4Z"
                  fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/>
            <path d="M14 24c3.4-4.1 6.7-6.1 10-6.1s6.6 2 10 6.1c-3.4 4.1-6.7 6.1-10 6.1s-6.6-2-10-6.1Z"
                  fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/>
            <circle cx="24" cy="24" r="2.2" fill="currentColor"/>
          </svg>
        </div>
        <div class="brand-copy">
          <div class="brand-name-row">
            <span class="brand-name">{config.APP_NAME}</span>
            <span class="brand-arabic" lang="ar" dir="rtl">{config.ARABIC_NAME}</span>
          </div>
          <span class="brand-subtitle">{config.SUBTITLE}</span>
        </div>
      </div>
      <div class="development-badge" role="status">
        <span class="status-dot" aria-hidden="true"></span>
        <span>{development_status}</span>
      </div>
    </header>
    """
    return gr.HTML(markup, elem_id="shafah-header")
