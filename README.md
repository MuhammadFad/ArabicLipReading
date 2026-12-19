# Arabic Lip Reading (LRW-AR)

Word-level Arabic lip reading on **LRW-AR** (100 Arabic words, ~20k clips, Al Jazeera-style news footage).
Plan: ResNet-18 + DC-TCN initialised from English LRW checkpoints, plus word-boundary indicators and
audio-to-visual knowledge distillation. Baseline to beat: Daou et al. 2025 (arXiv:2402.11520), 85.85 % top-1 on the official split.

**Status: data setup only. No model has been trained yet.** This repo currently contains the dataset audit,
preprocessing pipeline, boundary vectors and speaker-independent split.

## What is here

| Path | Purpose |
|---|---|
| `scripts/audit_dataset.py` | Checks clip counts, audio, CSV annotations (replicates the official "target word exactly once" filter) and near-duplicates. Writes `reports/audit/`. |
| `scripts/preprocess_lrwar.py` | Resumable, parallel preprocessing: 96x96 grayscale mouth crops + 16 kHz mono wav per clip. Logs failures, aborts above 2 % failure rate. |
| `src/mouth_crop.py` | Mouth-ROI extraction. Wraps the official LRW-AR repo's helpers (dlib landmarks, mean-face alignment) and fixes its crashes on frames with no detected face. |
| `src/boundaries.py` | Per-frame binary vector (1 while the target word is spoken) from the annotation CSV, using each clip's real fps. |
| `tests/test_boundaries.py` | Unit tests for the boundary vectors (includes a hand-checked real clip). |
| `scripts/make_contact_sheet.py` | PNG grid of mouth crops for visual checks. |
| `scripts/speaker_cluster.py` | LRW-AR has no speaker ids, so this clusters face embeddings into pseudo-speakers and builds a speaker-independent split. |
| `splits/split_official.csv` | Official train/val/test split plus a flag for clips the official loader keeps. |
| `splits/split_speaker_independent.csv` | Whole speaker clusters assigned to train/val/test (no overlap). |
| `reports/` | Audit report/summary, contact sheets, speaker cluster sheets. |
| `LWR_AR.ipynb` | Exploration notebook. |
| `README_SETUP.md` | Every command used to set up and run the above, in order. |

Not in git (see `.gitignore`): the dataset (`LRW-AR/`), `checkpoints/`, `third_party/` (clones of Ma et al. and the official LRW-AR repo), and the processed data in `C:\lrwar\processed\`.

## Quick start
See [README_SETUP.md](README_SETUP.md) for the full, reproducible setup (conda env `lrwar`, Python 3.10, torch cu121, dlib, ffmpeg).
Run Python with `-X utf8` (Arabic folder names). In short:

```bash
python -X utf8 scripts/audit_dataset.py
python -X utf8 scripts/preprocess_lrwar.py            # -> C:\lrwar\processed\<split>\<word>\<clip>.{npz,wav}
python -X utf8 -m src.boundaries                      # -> <clip>.boundary.npy
python -X utf8 scripts/speaker_cluster.py embed --face-crop
python -X utf8 scripts/speaker_cluster.py cluster --target 36
python -X utf8 scripts/speaker_cluster.py split
python -X utf8 -m unittest tests.test_boundaries -v
```

## Key findings about the data (details in `reports/audit/audit_report.md`)
- 19,962 clips, not 20,000 (38 missing); 35 word/split cells deviate from 160/20/20.
- The official loader keeps only clips where the target word appears exactly once: 18,683 kept, 1,279 (6.41 %) dropped.
- 976 clips are 29.97/30/23.98 fps rather than 25 (resampled to 25 fps for training). All clips have audio (an earlier "6 clips without audio" was an audit bug, fixed).
- Preprocessing: 19,962 / 19,962 clips, 0 failures.
- Speaker clustering is imperfect: 36 clusters but very unbalanced, and several large clusters merge multiple people.
  The speaker-independent val/test sets therefore contain only male presenters. Treat them as a first version and
  check `reports/speakers/` before relying on them.

## Data formats
- Crops: `<split>/<word>/<clip>.npz` with `data` (uint8 `[T,96,96]`) and `landmarks` (int16 `[T,68,2]`).
- Audio: `<clip>.wav`, 16 kHz mono.
- Boundary: `<clip>.boundary.npy`, uint8 `[T]`, only for clips whose CSV contains the target word exactly once.
- Clip ids are `<number>_<word>`; the number is **not** unique across clips, so use `word/clip` as the key (as in the split CSVs).

## Credits
Dataset and official code: Daou, Rekik, Ben-Hamadou, Kallel (https://github.com/crns-smartvision/lrwar).
Pretrained LRW models and the TCN lipreading code: Ma et al. (https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks).
