# Shafah · شفاه

**Arabic Visual Speech Recognition**

## Purpose

Shafah is an academic research demonstration for Arabic word-level visual speech
recognition using deep learning. Its planned sections are Lip Reader, Compare Models,
Research, and Vocabulary.

## Development phase

This repository contains the Phase 1 frontend shell: application identity, navigation,
visual design system, and representative layouts. Inference, video preprocessing,
research report loading, and vocabulary data are not connected. No numerical results
or predictions are displayed.

## Folder structure

```text
app/
├── __init__.py
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── assets/
│   └── styles.css
└── components/
    ├── __init__.py
    ├── header.py
    ├── lip_reader.py
    ├── comparison.py
    ├── research.py
    └── vocabulary.py
```

`app.py` assembles the Gradio Blocks interface. Each tab is built in its own component
module. Branding, local launch settings, and the stylesheet path are centralized in
`config.py`; shared visual tokens and layout rules live in `assets/styles.css`.

## Python environment setup

Use Python 3.10 or later. To keep the research environment unchanged, create a separate
virtual environment.

### Windows PowerShell

```powershell
py -3.13 -m venv "$env:USERPROFILE\.venvs\shafah"
& "$env:USERPROFILE\.venvs\shafah\Scripts\python.exe" -m pip install -r app\requirements.txt
```

### macOS or Linux

```bash
python3 -m venv "$HOME/.venvs/shafah"
"$HOME/.venvs/shafah/bin/python" -m pip install -r app/requirements.txt
```

The direct frontend dependency is pinned to Gradio 6.34.0. No model, CUDA, cache,
training, or Hugging Face packages are required to start this shell.

## Launch locally

From the repository root:

```powershell
& "$env:USERPROFILE\.venvs\shafah\Scripts\python.exe" -m app.app
```

On macOS or Linux, use the Python executable from the virtual environment created above:

```bash
"$HOME/.venvs/shafah/bin/python" -m app.app
```

The local development server binds to `127.0.0.1:7860`. Public Gradio sharing is disabled.

## Current limitations

- Video input and inference controls are disabled; no video is processed.
- Model comparison shows configuration metadata only, not performance results.
- Research charts and metric cards are empty.
- Vocabulary search and data are unavailable; no words or translations are populated.
- No trained weights, training cache, CUDA, dlib, external research repositories, or
  Hugging Face credentials are needed or loaded by the application shell.
