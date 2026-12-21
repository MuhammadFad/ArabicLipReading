# Shafah · شفاه

**Arabic Visual Speech Recognition**

Shafah is a modular Gradio research application for Arabic word-level lip reading across 100 classes (`sorted_labels.txt`), with four tabs: **Lip Reader**, **Compare Models**, **Research**, and **Vocabulary**.

## Key features

- **Lip Reader & Compare Models**: Video upload/webcam input, container validation (MP4/MOV, WebM), shared session state, word-timing controls (automatic, manual non-destructive, annotated dataset examples), explicit simulated mode, and genuine PyTorch inference hooks with animated mouth-crop previews.
- **Vocabulary Explorer**: Self-contained 100-class Arabic vocabulary (`app/data/vocabulary.json`) preserving exact `sorted_labels.txt` order (indices 0–99), with diacritic-insensitive Arabic, vocalised, transliteration, English, and index search.
- **Research Dashboard**: Dependency-free SVG charts and tables built strictly from genuine repository reports under `reports/` plus the extensible `app/data/research_results.json` manifest (pilot validation, published paper reference, full training, test, and CV clearly separated).
- **Preprocessing (`app/services/preprocessing.py`)**: Training-parity 29-frame windowing, 96→88 centre crop, `(x/255 - 0.421) / 0.165` normalization, non-zero boundary vectors, motion-based interval estimation, and `MouthCropper` integration when `cv2`/`dlib` + landmark assets are present.
- **Real Inference (`app/services/inference.py`)**: Supports `E_Baseline`, `E1`, `E2`, `E3`, and `E5` (`E4` audio teacher excluded). Automatically selects CUDA when available with CPU fallback. Rejects English LRW initialization weights as Arabic classifiers and never silently substitutes simulated predictions for real inference.

## Local development launch

```powershell
# Activate the Shafah venv and launch from repository root
& "$env:USERPROFILE\.venvs\shafah\Scripts\python.exe" -m app.app
```

Default URL: `http://127.0.0.1:7860` (override with `SHAFAH_SERVER_PORT`).

To run unit tests:

```powershell
& "$env:USERPROFILE\.venvs\shafah\Scripts\python.exe" -m unittest discover -s app/tests -v
```

## Connecting real models & preprocessing

Install optional inference dependencies:

```powershell
pip install -r app/requirements-inference.txt
```

Set environment variables (never hardcode credentials):

- `SHAFAH_MODELS_DIR`: folder containing `<MODEL_ID>.pt` or `<MODEL_ID>/best.pt` (default: `checkpoints/arabic`)
- `SHAFAH_CKPT_E_BASELINE`, `SHAFAH_CKPT_E1`, `SHAFAH_CKPT_E2`, `SHAFAH_CKPT_E3`, `SHAFAH_CKPT_E5`: explicit per-model checkpoint paths
- `SHAFAH_HF_MODEL_REPO`: Hugging Face Model Hub repo hosting trained Arabic weights (set `HF_TOKEN` if private)
- `SHAFAH_SHAPE_PREDICTOR` / `SHAFAH_MEAN_FACE`: paths to `shape_predictor_68_face_landmarks.dat` and `mean_face_landmarks.txt`
- `SHAFAH_ENABLE_SIMULATED_INFERENCE=false`: disable simulated fallback

## Updating research results

Append verified runs to `full_training_results`, `test_evaluations`, or `cross_validation_results` in `app/data/research_results.json`. Pilot C/D charts automatically read CSV files under `reports/pilot/`.

## Curated dataset demos

Add approved, locally available entries to `DATASET_EXAMPLES` in `app/config.py` with `example_id`, `video_path`, `display_name`, `arabic_ground_truth`, `word_start_time`, and `word_end_time`. Do not commit or redistribute LRW-AR recordings.

## Hugging Face Spaces deployment

Deployment artifacts live under `app/`:

- `app/space_app.py`: Space entry point (CPU-compatible, binds `0.0.0.0:7860`).
- `app/deploy/HF_SPACE_README.md`: Space YAML card and licensing notes.
- `app/deploy/hf_spaces_workflow.yml`: GitHub Actions workflow template (copy to `.github/workflows/deploy_hf_space.yml` and configure `HF_TOKEN` secret + `HF_SPACE_ID` variable).

Git-ignored assets (`LRW-AR/`, `checkpoints/`, `third_party/`, `sp.bz2`) are excluded from deployment uploads.
