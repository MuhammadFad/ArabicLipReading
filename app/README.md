# Shafah · شفاه

**Arabic Visual Speech Recognition**

## Purpose and phase

Shafah is an academic research demonstration for Arabic word-level visual speech
recognition. Phase 2 adds an interactive Lip Reader shell: custom video upload and
webcam recording, video validation and playback, model selection, word timing, and a
clearly marked development-only simulated prediction. The Compare Models, Research,
and Vocabulary tabs remain visual foundations.

The simulation does not inspect video pixels, represent a trained model, or create
research results. No Arabic-trained checkpoint is currently verified for real inference.

## Structure

```text
app/
├── __init__.py
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── assets/
│   └── styles.css
├── components/
│   ├── __init__.py
│   ├── header.py
│   ├── lip_reader.py
│   ├── lip_reader_callbacks.py
│   ├── comparison.py
│   ├── research.py
│   └── vocabulary.py
├── data/
│   └── models.json
└── services/
    ├── __init__.py
    ├── model_registry.py
    ├── mock_inference.py
    └── video.py
```

`app.py` assembles the Blocks interface. The Lip Reader UI and session-scoped callback
logic are separated from the model registry, media validation, and development mock
service. Model definitions in `data/models.json` are based on the repository configs:
E_Baseline is distinct from E1, E3/E5 require boundary input, and E4 remains the audio
teacher rather than a selectable visual model. Every listed model is unavailable for
real inference until an Arabic-trained checkpoint is verified.

## Environment setup

Use Python 3.10 or later in an isolated frontend virtual environment; the existing
research environment is not required.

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

The direct dependency remains pinned to Gradio 6.34.0. Video container metadata is
validated using the Python standard library; no Torch, dlib, ffmpeg, CUDA, or training
dependencies are required.

## Launch locally

From the repository root, activate the Shafah environment and run:

```powershell
python -m app.app
```

Or invoke the environment directly:

```powershell
& "$env:USERPROFILE\.venvs\shafah\Scripts\python.exe" -m app.app
```

The server binds to `127.0.0.1:7860`. Public Gradio sharing is disabled.
If that port is occupied, set `SHAFAH_SERVER_PORT` to an available local port before
launching (for example, `7861`).

## Development controls

- `SHAFAH_DEVELOPMENT_MODE` defaults to `true`. Setting it to `false` disables the
  simulated inference path.
- `SHAFAH_ENABLE_SIMULATED_INFERENCE` defaults to the development-mode value. Set it
  to `false` to disable mock predictions while leaving development mode on. Enabling
  this variable cannot enable simulation outside development mode.
- Custom uploads accept supported MP4/MOV and WebM video content, up to 100 MB and
  15 seconds. The browser video player must also support the video's codec.
- The development mock does not read video or audio content. If an uploaded file
  contains audio, it is retained only with the temporary video and is not used.
- Automatic timing uses a one-second interval centred in the clip (or the full clip
  when shorter). This is only a provisional timing heuristic, not speech activity
  detection. Manual start/end values only describe a word interval and never trim or
  alter the video.
- No dataset examples are configured. To add an approved local example, add an entry
  to `DATASET_EXAMPLES` in `config.py` with `example_id`, `video_path`, `display_name`,
  `arabic_ground_truth`, `word_start_time`, and `word_end_time`. Do not copy or
  redistribute dataset recordings.
- Gradio holds uploads in its temporary cache. Cache cleanup runs every 10 minutes
  and removes files older than one hour; Reset clears the current session's UI state.

### Disable simulated predictions (PowerShell)

```powershell
$env:SHAFAH_ENABLE_SIMULATED_INFERENCE = "false"
python -m app.app
```

## Limitations

- The mock service returns deterministic illustrative words and probabilities. Every
  result is badged **Simulated prediction** and states that it is not derived from the
  uploaded video. Results are not saved as research data.
- No real model loading, facial landmark extraction, mouth cropping, speech activity
  detection, boundary tensor construction, or model-specific video preprocessing is
  implemented.
- E1/E2 can use timing to position a future 29-frame window; they do not consume an
  explicit boundary channel. E3/E5 will require one when a real preprocessing service
  is added.
- Dataset Demo is unavailable until approved annotated examples are configured.
- The other three tabs remain non-functional visual shells; there are no loaded
  experimental metrics, vocabulary entries, or model comparison results.
- Webcam access depends on browser permissions and available hardware. Browser playback
  depends on codec support.
