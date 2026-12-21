# Shafah · شفاه

**Arabic Visual Speech Recognition**

Shafah is a modular Gradio research application for Arabic word-level lip reading across 100 classes (`sorted_labels.txt`), with four tabs: **Lip Reader**, **Compare Models**, **Research**, and **Vocabulary**.

## Key features

- **Lip Reader & Compare Models**: Video upload/webcam input, container validation (MP4/MOV, WebM), shared session state, word-timing controls (automatic, manual non-destructive, annotated dataset examples), explicit simulated mode, and genuine PyTorch inference hooks with animated mouth-crop previews.
- **Vocabulary Explorer**: Self-contained 100-class Arabic vocabulary (`app/data/vocabulary.json`) preserving exact `sorted_labels.txt` order (indices 0–99), with diacritic-insensitive Arabic, vocalised, transliteration, English, and index search.
- **Research Dashboard**: Dependency-free SVG charts and tables built strictly from genuine repository reports under `reports/` plus the extensible `app/data/research_results.json` manifest (pilot validation, published paper reference, full training, test, and CV clearly separated).
- **Preprocessing (`app/services/preprocessing.py`)**: the same `src.mouth_crop.MouthCropper` crop as the training data (run in a separate process, see `app/services/crop_worker.py`), resampling to 25 fps by timestamp, 96→88 centre crop and `(x/255 - 0.421) / 0.165` normalization. It feeds each model exactly the input it was evaluated with (`src/eval_test.py`):
  - **Annotated / Manual timestamps** → 29 frames centred on the word + true boundary (= the training input);
  - **No timestamps** → every 25 fps frame of the clip + the mean official-train span 0.329–0.777 s (the evaluated no-timestamp condition, LRW-AR clips of 29–32 frames). Longer clips get 29 frames centred on the clip and are flagged as *not evaluated*.
- **Real Inference (`app/services/inference.py`)**: all 8 trained visual models in `app/data/models.json` (`E5b` default, `E3_C4`, `E5`, `E3`, `E2_C28`, `E2`, `E1`, `E_Baseline`; `E4` audio teacher excluded), each tied to its run's `runs/<run>/best.pt` and checked against that run's `config.json`. CUDA when available, else CPU (`SHAFAH_DEVICE=cpu|cuda` to force). Rejects English LRW initialization weights and never substitutes simulated predictions for real inference.

## Local development launch

```bash
# project env (Git Bash), from the repository root
E=/c/Users/LaptopV/miniforge3/envs/lrwar; export PATH="$E:$E/Library/bin:$E/Library/mingw-w64/bin:$E/Scripts:$PATH" PYTHONUTF8=1
python -X utf8 -m app.app
```

(or the Shafah venv: `& "$env:USERPROFILE\.venvs\shafah\Scripts\python.exe" -m app.app`).

Default URL: `http://127.0.0.1:7860` (override with `SHAFAH_SERVER_PORT`).

To run unit tests:

```powershell
python -X utf8 -m unittest discover -s app/tests -v
```

`app/tests/test_real_inference.py` checks the input plan against `src/data/windowing.py` / the eval windows and,
where the checkpoints and LRW-AR validation videos are present, runs E5b on validation clips and compares with the
logged validation predictions (skipped elsewhere).

## Connecting real models & preprocessing

Install optional inference dependencies:

```powershell
pip install -r app/requirements-inference.txt
```

Set environment variables (never hardcode credentials):

Checkpoints are found in this order: `SHAFAH_CKPT_<MODEL_ID>` → `SHAFAH_MODELS_DIR` → the registry's
`checkpoint_reference` (`runs/<run>/best.pt`, on by default; `SHAFAH_USE_RUN_CHECKPOINTS=false` to turn off) →
`SHAFAH_HF_MODEL_REPO`.

- `SHAFAH_MODELS_DIR`: folder containing `<MODEL_ID>.pt` or `<MODEL_ID>/best.pt` (default: `checkpoints/arabic`)
- `SHAFAH_CKPT_E5B`, `SHAFAH_CKPT_E3_C4`, `SHAFAH_CKPT_E5`, `SHAFAH_CKPT_E3`, `SHAFAH_CKPT_E2_C28`, `SHAFAH_CKPT_E2`, `SHAFAH_CKPT_E1`, `SHAFAH_CKPT_E_BASELINE`: explicit per-model checkpoint paths (a `config.json` next to it is checked when present)
- `SHAFAH_HF_MODEL_REPO`: Hugging Face Model Hub repo hosting trained Arabic weights (set `HF_TOKEN` if private)
- `SHAFAH_SHAPE_PREDICTOR` / `SHAFAH_MEAN_FACE`: paths to `shape_predictor_68_face_landmarks.dat` and `mean_face_landmarks.txt`
- `SHAFAH_ENABLE_SIMULATED_INFERENCE=false`: disable simulated fallback

## Updating research results

`app/data/research_results.json` is generated, not hand-edited: `python -X utf8 -m app.tools.import_results` reads
`runs/<run>/summary.json`, the validation `metrics.json` files, `runs/test_eval_ledger.csv` and
`runs/cv_E3_c4aug_spkbal_k5/cv_summary.json`, and records the source of every entry. Pilot C/D charts read CSV files
under `reports/pilot/`.

## Curated dataset demos

`python -X utf8 -m app.tools.make_dataset_examples` writes `app/data/dataset_examples.json`: 10 official
**validation** clips (classes 0, 10, …, 90; lowest cache index; chosen without looking at any prediction) with the
word start/end from the training index. Only clips present locally are offered. The test split is never used by the
app. Do not commit or redistribute LRW-AR recordings (the JSON holds only paths and times).

## Hugging Face Spaces deployment

Deployment artifacts live under `app/`:

- `app/space_app.py`: Space entry point (CPU-compatible, binds `0.0.0.0:7860`).
- `app/deploy/HF_SPACE_README.md`: Space YAML card and licensing notes.
- `app/deploy/hf_spaces_workflow.yml`: GitHub Actions workflow template (copy to `.github/workflows/deploy_hf_space.yml` and configure `HF_TOKEN` secret + `HF_SPACE_ID` variable).

Git-ignored assets (`LRW-AR/`, `checkpoints/`, `third_party/`, `sp.bz2`) are excluded from deployment uploads.
