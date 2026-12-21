# VIVA BRIEF: Arabic word-level lip reading on LRW-AR (what this repo actually does)

Written from the code, configs, run folders and `HYPERPARAMS_LOG.md` as of 2026-12-21. Every claim has a `file:line`
reference. Where the code and the notes disagree, **the code wins** and the mismatch is marked **MISMATCH**. Things
the repo cannot answer are marked **UNKNOWN** (with where I looked).

Conventions:
- `TP/` = `third_party/Lipreading_using_Temporal_Convolutional_Networks/lipreading/` (Ma et al.'s code, commit
  `0cc99fab`, not edited, not in git: `README.md:27`).
- `cache/` = `C:/lrwar/cache/` (outside the repo; `configs/paths.yaml:6`).
- "Verified on CPU" = I instantiated the model on CPU with the GPU hidden (`CUDA_VISIBLE_DEVICES=-1`, asserted
  `torch.cuda.is_available() == False`). No training was run and no code was changed.

---

## 0. One-paragraph summary

The project classifies 100 Arabic words from 29-frame grayscale mouth videos.
- **Model:** ResNet-18 with a 3-D conv stem and a densely connected TCN (DC-TCN), from Ma et al. Initialised from
  Ma et al.'s English LRW checkpoints; only the classifier head is replaced (`src/models/visual.py:56-66`).
- **Comparisons:**
  - random vs English init (E1 vs E2);
  - an extra per-frame word-boundary input (E3);
  - augmentations that make the boundary model work without timestamps (E3+C4);
  - audio→visual knowledge distillation (E4 teacher → E5 / E5b);
  - a reproduction of the Daou et al. visual-only baseline (E_Baseline).
- **Protocol:** every model is one seed, selected on val, and scored on the official test split once (ledger
  `runs/test_eval_ledger.csv`). The C4 recipe also ran on a speaker-independent split built from face-embedding
  clusters.
- **Best official-test top-1:**
  - E5: 95.06 % and E3: 94.95 %, both with timestamps;
  - E5b: 92.48 % and E3+C4: 91.72 %, without timestamps;
  - against Daou et al.'s reported 85.85 % (`reports/results/final_eval/summary_test.csv:10-21`;
    `HYPERPARAMS_LOG.md:793-802`).

---

## 1. Repo map

| Path | What it does | Ref |
|---|---|---|
| `scripts/audit_dataset.py` | Counts clips, fps, resolutions, audio, CSV annotations; replicates the "target word exactly once" filter; near-duplicate fingerprinting. Writes `reports/audit/` | `README.md:14`, `reports/audit/audit_summary.json` |
| `scripts/preprocess_lrwar.py` | Resumable parallel preprocessing: 96×96 grayscale mouth crops (`.npz`, + 68 landmarks) and 16 kHz mono wav (ffmpeg) per clip | `scripts/preprocess_lrwar.py:1-10,56-57` |
| `src/mouth_crop.py` | Wrapper around the official LRW-AR crop helpers (dlib landmarks, mean-face warp); interpolates frames with no face | `src/mouth_crop.py:119-133` (docstring) |
| `src/boundaries.py` | Per-native-frame boundary vectors from the CSV (superseded for training by the cache windows) | `src/boundaries.py:1-17`, `HYPERPARAMS_LOG.md:44` |
| `scripts/speaker_cluster.py` | Face embeddings → pseudo-speaker clusters → `splits/split_speaker_independent.csv` and `splits/split_official.csv` | `scripts/speaker_cluster.py:4-5,187-260` |
| `src/data/windowing.py` | 29-frame 25 fps window centred on the word; fps resampling; boundary rule; audio window | `src/data/windowing.py:1-44` |
| `src/data/build_cache.py` | Applies the drop filter, writes `frames.npy`/`audio.npy`/`boundary.npy`/`index.csv`/`cache_info.json` | `src/data/build_cache.py:1-11,306-362` |
| `src/data/dataset.py` | Dataset: crop/flip/normalise/time mask, boundary aug (C27), time shift (C28), GPU mixup, splits | `src/data/dataset.py:1-253` |
| `src/data/build_eval_windows.py` | Eval-only windows: fixed-centre, full clip, true/average-span boundaries, per split/part | `src/data/build_eval_windows.py:1-23` |
| `src/data/build_cv_windows.py` | Full-clip frames for the CV pool (only the frames outside the cache window) | `src/data/build_cv_windows.py:1-18` |
| `src/models/visual.py` | `LipReader` wrapper: builds Ma et al.'s `Lipreading` (ResNet-18 + DC-TCN, Swish), strict checkpoint load, new 100-way head | `src/models/visual.py:1-83` |
| `src/models/audio.py` | Same wrapper with `modality="audio"` (1-D ResNet-18 + DC-TCN) | `src/models/audio.py:1-10` |
| `src/models/e_baseline.py` | Daou et al. VO reproduction: 3-D stem + ResNet-18 (PReLU) + 4-block MS-TCN | `src/models/e_baseline.py:1-107` |
| `src/losses.py` | CE (+ label smoothing) and KD loss | `src/losses.py:1-27` |
| `src/train.py` | **The trainer** for E1–E5b and every pilot. Optimiser, schedule, AMP, mixup, KD, checkpoints, resume, final eval | `src/train.py:1-14,161-340` |
| `src/e_baseline.py` | Separate trainer for E_Baseline (variable-length clips, no warmup, no clipping) | `src/e_baseline.py:1-8,241-318` |
| `src/teacher.py` | E4: trains the audio teacher, then writes `teacher_logits.npy` for the training clips (optional cross-fit) | `src/teacher.py:1-15,216-270` |
| `src/guarded_train.py` | `src.train` plus a divergence stop (best val < 20 % after epoch 8); used by E5b / E2_c28 | `src/guarded_train.py:1-9,69` |
| `src/e1_full_check.py`, `src/e3_full_check.py`, `src/full_check.py` | Pre-run / resume checks: config = expected, cache index sha, training-code sha, TCN revision, log/checkpoint consistency, teacher sha, speaker disjointness | `src/e1_full_check.py:59-82`, `src/full_check.py:18-47,70-102,110-166` |
| `scripts/full_run.sh`, `scripts/E1_full.sh`, `scripts/E3_full.sh`, `scripts/E_Baseline.sh` | Run one full experiment: check, train/resume, report | `scripts/full_run.sh:1-54` |
| `src/evaluate.py` | Metrics (top-1/5, macro P/R/F1, confusion matrix, per-word accuracy, confused pairs), optional TTA | `src/evaluate.py:69-128` |
| `src/eval_windows.py` | Timestamp-free evaluation on val (window × boundary grid); shared `run_model` | `src/eval_windows.py:1-18,63-79` |
| `src/eval_test.py` (+ `scripts/eval_test.py`) | Final evaluation in 3 fixed conditions, test ledger, paired McNemar + bootstrap | `src/eval_test.py:1-23,39-41,152-186` |
| `src/cv.py`, `scripts/cv_c4aug.sh`, `configs/cv.yaml` | K-fold CV (stratified / speaker-grouped / speaker-balanced) | `src/cv.py:1-35`, `scripts/cv_c4aug.sh:1-30` |
| `src/sweep.py`, `configs/sweep.yaml` | One-factor-at-a-time sweep around E2 (**only ever run as a 1-epoch smoke test**, §8) | `src/sweep.py:1-10`, `runs/sweep_sub300/sweep_results.csv` |
| `src/report_plots.py` | Curves, results.md, baseline bar chart from `runs/*` (expects `summary.json` with a `test` entry) | `src/report_plots.py:1-11,157-166` |
| `src/report_assets.py` | All report tables/figures from logged files → `reports/results/assets/` | `HYPERPARAMS_LOG.md:659-668` |
| `src/*_report.py` | Per-experiment markdown reports (E1, E3, Baseline, full runs, pilots) | docstrings of each file |
| `src/speedtest.py` | channels_last / cudnn.benchmark speed test (Pilot D step 2) | `HYPERPARAMS_LOG.md:201-207` |
| `scripts/pilot*.sh`, `scripts/phase0_smoke.sh`, `scripts/run_full.sh` | Pilot drivers, smoke tests, the original (never executed) full plan incl. E6 | `scripts/run_full.sh:2,17-18` |
| `colab/*.ipynb` | One Colab notebook per experiment (T4). `E3_c4aug_spk_full_colab_done.ipynb` holds the saved outputs of the speaker run | `HYPERPARAMS_LOG.md:944-947` |
| `app/` | "Shafah" Gradio front end (teammate): Lip Reader / Compare / Research / Vocabulary tabs, preprocessing parity, real-inference hooks | `app/README.md:1-15` |
| `tests/` | 34 unit tests (boundaries, windowing, losses, options, subset, E1 full, E_Baseline) | `tests/*.py` (34 `def test`) |

**App status (updated after C42, `HYPERPARAMS_LOG.md` "App made functional"):**
- All 8 trained visual models are served from their `runs/<run>/best.pt`. E5b is the default (best val without
  timestamps), and E3_C4, E5b and E2_C28 are included (`app/data/models.json`, `app/components/lip_reader_callbacks.py:42`).
- Inputs follow the evaluated protocols (`app/services/preprocessing.py:251`, `plan_model_input`):
  - manual/annotated timing gives the word-centred window + true boundary;
  - "No timestamps" gives the full clip + mean train span.
  - The old motion heuristic is no longer used for inference.
- Parity was verified on val: crops are bit-identical on 59 clips, and all 8 models agree with the logged val
  predictions on 12 clips (Δprob ≤ 0.002).
- Mouth cropping runs in a subprocess because of a torch / dlib OpenMP DLL clash on Windows
  (`app/services/crop_worker.py`).
- The results registry is generated from the logged files (`app/tools/import_results.py`).
- Accuracy on custom (non-LRW-AR) recordings is **UNKNOWN** (never measured).

---

## 2. Data and preprocessing

### 2.1 Raw dataset facts (audit)
- 19,962 clips, not 20,000 (38 missing): train 15,975 / val 1,997 / test 1,990
  (`reports/audit/audit_summary.json` keys `total_clips`, `clips_per_split`).
- Frame counts are mostly 30 (9,512) or 31 (9,413). fps: 25.0 for 18,986 clips, 29.97 for 512, 30.0 for 461,
  23.98 for 3. Resolution 256×256 for 19,831 clips (same file: `frame_count_dist`, `fps_dist`,
  `resolution_dist`).
- Audio: 44.1 kHz (14,654 clips) or 48 kHz (5,308) in the mp4; 0 clips without audio (`audio_sample_rates`,
  `clips_without_audio`; the earlier "6 without audio" was an ffprobe bug, `HYPERPARAMS_LOG.md:48`).
- Target-word duration: median 0.409 s, p5 0.18 s, p95 0.87 s (`audit_summary.json` → `target_word_duration_s`).

### 2.2 Mouth crop (method, size, colour)
- dlib frontal-face detector (upsample 1) + 68-point shape predictor (`src/mouth_crop.py:164-180`,
  `scripts/preprocess_lrwar.py:74`).
- Frames without a face get linearly interpolated landmarks (`src/mouth_crop.py:183-195`). In practice no clip
  needed it (`HYPERPARAMS_LOG.md:42`).
- Crop algorithm, identical to the official `crop_mouth_region` (`src/mouth_crop.py:197-218`):
  - landmarks are smoothed over a 5-frame window (`SMOOTH_WIN = 5`, `:147`);
  - a similarity warp maps the 5 stable points (ids 33, 36, 39, 42, 45; `:146`) onto the mean face in a 256×256
    frame (`:145`);
  - then a **96×96 patch** is cut, centred on the mouth landmarks 48–67 (`:211`).
- **Grayscale:** `cv2.COLOR_BGR2GRAY` per frame (`src/mouth_crop.py:228`); stored uint8 `[T,96,96]`
  (`scripts/preprocess_lrwar.py:6`).
- Result: 19,962 / 19,962 clips, 0 failures (`README.md:47`, `README_SETUP.md:89`).
- Training/eval crop to **88×88**:
  - train: a random 88×88 crop, the same for all frames (`src/data/dataset.py:165-166`);
  - eval: the centre crop (`:169-171`; `CROP = 88`, `:22`).

### 2.3 Frame count and fps handling
- The model always sees a **29-frame window at 25 fps** in training (`src/data/windowing.py:15-16`).
- **Resampling by timestamp (nearest frame):**
  - output frame k covers [k/25, (k+1)/25);
  - its pixels come from source frame `floor((k+0.5)/25 · fps_src)` (`src/data/windowing.py:3-5,26`);
  - this is the identity for 25 fps clips.
- **Window placement:**
  - the middle frame (index 14) is the frame containing the word centre (start+end)/2 (`:7-8,23-25`);
  - frames outside the clip repeat the first/last source frame (`:27-28`).
- **The 976 vs 910 non-25 fps clips (your notes say 976):**
  - 976 = 512 + 461 + 3 non-25 fps clips among **all 19,962 raw clips** (`audit_summary.json` → `fps_dist`;
    `README.md:46`, `README_SETUP.md:88`, `HYPERPARAMS_LOG.md:44`).
  - Among the **18,683 kept clips** actually trained on, the cache counts **910** resampled clips
    (`cache/cache_info.json` → `resampled_non25fps_clips`, computed at `src/data/build_cache.py:355`;
    `HYPERPARAMS_LOG.md:15`).
  - Both numbers are right; they count different sets. Quote 910 for the training data.
- Padding: 6,792 kept clips need edge padding, 13,606 padded frames in total (`cache_info.json`;
  `HYPERPARAMS_LOG.md:16`).
- Audio over the same window: samples `[k0·640, (k0+29)·640)` = 18,560 samples at 16 kHz, zero-padded
  (`src/data/windowing.py:36-44`; `src/data/build_cache.py:334`).

### 2.4 Normalisation
- `x/255`, then `(x − 0.421) / 0.165` (`src/data/dataset.py:21,163,172`).
- These are **LRW statistics** (what Ma et al.'s checkpoints expect; `src/data/dataset.py:4`), not recomputed on
  LRW-AR. The same constants are used at eval (`src/eval_windows.py:74`) and in the app (`app/README.md:10`).
- Audio: int16/32768, then per-utterance zero-mean / unit-std (`src/data/dataset.py:181-192`).

### 2.5 Word boundaries / timestamps
- **Source:** each clip's CSV with header `conf,end,start,word` (`src/boundaries.py:12`). The target word comes
  from the filename `<id>_<word>` (`:13`, `src/data/build_cache.py:308`).
- **How the CSV times were produced:** **UNKNOWN**. The "conf" column suggests an automatic aligner/ASR, but
  neither `README.md`, `third_party/lrwar/README.md` nor the audit says so.
- **Encoding:**
  - a binary vector over the 29 window frames: frame k = 1 iff its centre (k+0.5)/25 ∈ [start, end)
    (`src/data/windowing.py:29-30`);
  - if no frame qualifies, frame 14 is set (`:31-32`);
  - stored as `boundary.npy` uint8 `[N,29]` (`src/data/build_cache.py:262,330,347`).
- These are the **true annotated** times, not Ma et al.'s centred-from-duration boundary (`src/boundaries.py:9-10`,
  `HYPERPARAMS_LOG.md:43`).
- In the model the vector is a float `[B,T]` → `[B,T,1]` (`src/models/visual.py:71`), concatenated as a 513th
  feature (§3.5).

### 2.6 Which clips are dropped (the 1,279) and why
- **Rule:** keep a clip only if its CSV contains the target word **exactly once**. This is the official LRW-AR
  loader's rule, kept for comparability with Daou et al. (`src/data/build_cache.py:305-315`;
  `HYPERPARAMS_LOG.md:17`).
- **Dropped:** 1,279 of 19,962 (6.41 %):
  - 1,262 with **zero** occurrences and 17 with **multiple** (`cache/cache_info.json` → `dropped_detail`);
  - by split: train 1,026, val 124, test 129 (same file).
- **Kept:** 18,683 = train **14,949** / val **1,873** / test **1,861** (`cache_info.json` → `kept_by_split`;
  asserted in `src/e_baseline.py:32,60`).
- Words losing the most clips: إن 82, للجزيرة 62, الموجز 54 (`audit_summary.json` →
  `dropped_by_word_top15`).
- Note: the drop applies to **test** too, so test excludes clips with an ambiguous or missing annotation.

### 2.7 Official split vs speaker-independent split
- **Official:** the dataset's own train/val/test folders (`src/data/dataset.py:38-39`). LRW-AR ships no speaker
  ids, so **speakers overlap across official splits** (that is why the speaker split exists:
  `scripts/speaker_cluster.py:1`, `README.md:20`).
- **Speaker-independent** (`splits/split_speaker_independent.csv`, read at `src/data/dataset.py:40-42`):
  - **Embeddings:** facenet `InceptionResnetV1(vggface2)` on 3 frames per clip, using a tight face crop from the
    dlib landmarks (×1.35 margin); embeddings averaged and L2-normalised (`scripts/speaker_cluster.py:85-125`;
    `HYPERPARAMS_LOG.md:45`).
  - **Clustering:** KMeans with 300 micro-clusters → agglomerative clustering (average linkage, cosine) with
    distance threshold 0.52 → **36 clusters**, silhouette 0.536 (`scripts/speaker_cluster.py:130-157`;
    `reports/speakers/cluster_info.json`).
  - **Very unbalanced:** cluster sizes run from 3,288 down to 1 (`cluster_info.json` → `sizes`). Some clusters
    merge several people (`README.md:48-50`, `HYPERPARAMS_LOG.md:46`).
  - **Split search:** 20,000 random iterations (seed 0); only clusters with ≥ 100 clips may go to val/test; target
    about 10 % each. The score rewards the minimum per-word count and the cosine distance between val/test and
    train clusters (`scripts/speaker_cluster.py:214-235`).
  - **Result:** val = clusters 9, 12, 14; test = cluster 2; minimum val/test-to-train centroid distance 0.552
    (`reports/speakers/split_summary.json`).
  - **Counts after the drop filter**, which is what training uses (asserted by `src/full_check.py:70-102`):
    - train 14,761 clips / 32 clusters;
    - val 1,818 / 3 clusters (840 / 579 / 399);
    - test 2,104 / **1 cluster**;
    - all 100 words in each part; val/test have 9–37 clips per word (`HYPERPARAMS_LOG.md:862-866`).
  - Speaker-split parts mix official folders: e.g. the first row is an official *train* clip assigned to speaker
    *test* (`splits/split_speaker_independent.csv:2`).
- **MISMATCH (stale docs):** `README_SETUP.md:92` gives 15,851 / 1,897 / 2,214. Those are counts **before** the drop
  filter (`split_summary.json` → `clips` vs `kept_clips`). Also, `README.md:7` still says "No model has been trained
  yet".

---

## 3. Architecture (exactly as in the code)

All ResNet + DC-TCN models are Ma et al.'s `Lipreading` class, built by `build_lipreading`
(`src/models/visual.py:25-30`): `backbone_type="resnet"`, **`relu_type="swish"`**, `use_boundary` per experiment.
The DC-TCN options are copied from the released configs (`src/models/visual.py:21-22`).

### 3.1 3-D stem (video)
Source: `TP/model.py:115-127`.
- `Conv3d(1→64, kernel (5,7,7), stride (1,2,2), padding (2,3,3), bias=False)`.
- `BatchNorm3d(64)`.
- **Activation: Swish** (x·sigmoid(x), `TP/models/swish.py`), because `relu_type="swish"`
  (`src/models/visual.py:30`, `TP/model.py:120-121`). It is **not** ReLU, PReLU or LeakyReLU. The upstream default
  is PReLU (`TP/model.py:90`), overridden here.
- `MaxPool3d(kernel (1,3,3), stride (1,2,2), padding (0,1,1))`.
- Time is not downsampled (temporal stride 1): 29 frames in, 29 out.

### 3.2 ResNet-18 trunk
- `ResNet(BasicBlock, [2,2,2,2])` with Swish (`TP/model.py:103-106`; `TP/models/resnet.py:28-72,75-130`).
- **Block:** BasicBlock = conv3×3 → BN → Swish → conv3×3 → BN, then + residual → Swish (`TP/models/resnet.py:59-72`).
  The downsample path is conv1×1 (stride 2) + BN (`:13-17`).
- **Stages:** 64, 128, 256, 512 channels; strides 1, 2, 2, 2 (`TP/models/resnet.py:84-87`). Then
  `AdaptiveAvgPool2d(1)` (`:88`).
- **Reshaping:**
  - the stem output `[B,64,T,22,22]` is reshaped to `[B·T,64,22,22]` (frames become the batch,
    `TP/model.py:14-17,165`);
  - after the trunk, `[B·T,512]` → `view(B,T,512)` (`TP/model.py:170`).
- So the 2-D ResNet sees each frame independently; only the 3-D stem (5-frame kernel) and the TCN mix time.

### 3.3 DC-TCN (densely connected TCN)
Config (`src/models/visual.py:21-22`):
- `block_config=[3,3,3,3]` (4 dense blocks × 3 layers);
- `growth_rate_set=[384]*4`, `reduced_size=512`;
- `kernel_size_set=[3,5,7]` (multi-scale branches), `dilation_size_set=[1,2,5]`;
- `squeeze_excitation=True`, `dropout=0.2` (dropout is overridden by the config value, also 0.2:
  `src/models/visual.py:28`, `configs/*_full.yaml:10`).

Structure (`TP/models/densetcn.py:149-187`):
- **`transition0`:** Conv1d(512 → 512, k=1, no bias) + BN + **PReLU**, i.e. 513 → 512 with the boundary.
  - **Note:** this one layer is hard-coded PReLU even though the model is Swish (`TP/models/densetcn.py:160`).
  - Verified on CPU: `transition0 = [Conv1d, BatchNorm1d, PReLU]`, `transition1 = [Conv1d, BatchNorm1d, Swish]`.
- **4 dense blocks** (`_DenseBlock`, `TP/models/densetcn.py:104-132`):
  - layer i takes the concatenation of all earlier features (512, 896, 1280 channels) and adds 384 new channels;
  - block output 512 + 3·384 = **1664** channels;
  - layer i uses dilation `[1,2,5][i]` (`:113`).
- **Each dense layer** (`_ConvBatchChompRelu`, `TP/models/densetcn.py:39-101`):
  - **first multi-branch set:** for each kernel k ∈ {3,5,7}, an SE layer (reduction 16, `:50`;
    `TP/models/se_module.py:8-24`) on the input, then `TemporalConvLayer` = Conv1d(k, dilation d,
    padding (k−1)d) → BN → symmetric chomp → Swish (`:25-36`); each branch outputs 384/3 = 128 channels;
  - concat → Dropout(0.2) (`:53`);
  - **second multi-branch set:** the same three kernels, no SE (`:55`) → concat → Dropout(0.2) (`:57`);
  - residual: a 1×1 conv projection of the input (`n_inputs ≠ n_outputs`), add, then Swish.
  - Padding (k−1)d on both sides plus a symmetric chomp = **non-causal "same"** conv: T stays 29.
- **Transitions 1–3:** Conv1d(1664 → 512, k=1) + BN + Swish. Then a final `norm5` = BatchNorm1d(1664)
  (`TP/models/densetcn.py:187`).
- **Receptive field:**
  - **Convolutions alone:** each dense layer stacks two convs with max kernel 7, so it adds 2·6·d frames. Per block
    12·(1+2+5) = 96, so four blocks give 1 + 384 = **385 frames**. That is far more than the 29-frame input.
  - **In practice it is global:** each SE layer averages over the whole time axis, so every output frame depends on
    every input frame. Verified on CPU: with T = 801, the gradient of the centre output frame reaches all 801 input
    frames.
- **Temporal pooling:** mean over time of the 1664-dim features, per sample up to its length (`_average_batch`,
  `TP/model.py:20-21,80-85`). All frames count, the boundary does not gate the pooling, and the TCN keeps T, so any
  input length works (used by the full-clip eval, `src/eval_windows.py:13-14`).

### 3.4 Classifier head
- `Linear(1664 → 100)` with PyTorch default init. It **replaces** the checkpoint's 500-way LRW head after the
  strict load (`src/models/visual.py:65-66`).
- 166,500 parameters (verified on CPU).

### 3.5 How the boundary channel enters
- `LipReader.forward`: boundary `[B,T]` → `unsqueeze(-1)` → `[B,T,1]`, cast to the input dtype
  (`src/models/visual.py:71`).
- `Lipreading.forward`: after the ResNet, `torch.cat([x, boundaries], dim=-1)` gives `[B,T,512] ⊕ [B,T,1]` =
  **`[B,T,513]`** (`TP/model.py:179-180`). It is transposed to `[B,513,T]` and enters the DC-TCN, whose first
  layer is built with 513 inputs (`TP/model.py:144`, `:83`).
- So the boundary is **one extra channel of the TCN input, per frame**. It is never seen by the ResNet or the 3-D stem.
- Verified on CPU: the first DC-TCN conv weight is `(512, 513, 1)`; the boundary model has exactly **+512** parameters.
- Ablation hooks:
  - `zero_boundary` feeds zeros through the same channel (`src/models/visual.py:60,72-73`);
  - a no-boundary checkpoint can be loaded into a boundary model with a zero-initialised extra column
    (`src/models/visual.py:43-48`). Only the pilots used this, not the full runs.
- Audio model: lengths are divided by 640 (`TP/model.py:175`), and the same concat happens on its 29 feature frames.

### 3.6 Shapes and parameters (verified on CPU, batch 1)

**Video model** (E1/E2/E2_c28 without the boundary; E3/E3+C4/E5/E5b/speaker run with it). Input `[1,29,88,88]` →
`unsqueeze(1)` → `[1,1,29,88,88]`.

| Stage | Output shape | Params |
|---|---|---:|
| Conv3d (5,7,7) s(1,2,2) | (1, 64, 29, 44, 44) | 15,680 |
| BN3d + Swish + MaxPool3d | (1, 64, 29, 22, 22) | 128 (BN) |
| **3-D stem total** | (1, 64, 29, 22, 22) | **15,808** |
| reshape | (29, 64, 22, 22) | – |
| ResNet layer1 | (29, 64, 22, 22) | 147,968 |
| ResNet layer2 | (29, 128, 11, 11) | 525,568 |
| ResNet layer3 | (29, 256, 6, 6) | 2,099,712 |
| ResNet layer4 | (29, 512, 3, 3) | 8,393,728 |
| avgpool → view | (29, 512) → (1, 29, 512) | 0 |
| **ResNet-18 total** | (1, 29, 512) | **11,166,976** |
| [boundary concat] | (1, 29, 513) | – |
| transition0 | (1, 512, 29) | 263,680 (264,192 with the boundary) |
| denseblock1..4 (each) | (1, 1664, 29) | 9,426,816 each |
| transition1..3 (each) | (1, 512, 29) | 852,992 each |
| norm5 | (1, 1664, 29) | 3,328 |
| **DC-TCN total** | (1, 1664, 29) | **40,533,248** (40,533,760 with the boundary) |
| mean over T → Linear head | (1, 100) | **166,500** |
| **Total** | | **51,882,532** (no boundary) / **51,883,044** (boundary) |

- The totals match the logged runs: 51,882,532 for E1/E2/E2_c28 and 51,883,044 for E3-family runs
  (`runs/*/config.json` → `model.params`; `HYPERPARAMS_LOG.md:395,711-712`).

**Audio teacher (E4).** Input `[1,18560]` → `[1,1,18560]`. Parameters (`TP/models/resnet1D.py:75-100`):

| Stage | Output | Params |
|---|---|---:|
| Conv1d(1→64, k80, s4, p38) | (1, 64, 4640) | 5,120 |
| layer1..4 (64/128/256/512, strides 1/2/2/2) | (1, 512, 580) | 49,664 / 181,504 / 723,456 / 2,888,704 |
| AvgPool1d(k20, s20) | (1, 512, 29) | 0 |
| **1-D ResNet total** | | **3,848,576** |
| + boundary concat → DC-TCN (same as video) | (1, 1664, 29) | 40,533,760 |
| head | (1, 100) | 166,500 |
| **Total** | | **44,548,836** (= logged, `HYPERPARAMS_LOG.md:452`) |

- Total downsampling 4·2·2·2·20 = 640, so 29 audio feature frames line up with 29 video frames
  (`src/models/audio.py:3-4`).

**E_Baseline (Daou et al. VO reproduction, `src/models/e_baseline.py`).** Input `[1,29,88,88]`:

| Stage | Output | Params |
|---|---|---:|
| 3-D stem: Conv3d(1→64,(5,7,7),(1,2,2),(2,3,3)) + BN3d + **PReLU(64)** + MaxPool3d | (1, 64, 29, 22, 22) | 15,872 |
| ResNet-18, BasicBlocks with **PReLU** (`:12-27`); stage params 148,224 / 526,080 / 2,100,736 / 8,395,776 | (29, 512, 3, 3) → (1, 29, 512) | 11,170,816 |
| MS-TCN: 4 ScaleBlocks, dilations 1/2/4/8, three branches k=3/5/7 of 256 channels each (768), two conv sets per block, dropout 0.2, 1×1 residual projection in every block (`:50-77,94`) | (1, 768, 29) | 5,316,096 + 3 × 6,495,744 = 24,803,328 |
| temporal mean (length-masked) → Linear(768 → 100) | (1, 100) | 76,900 |
| **Total** | | **36,066,916** (= logged `runs/E_Baseline_official_s1_full/config.json` → `model.params`) |

- MS-TCN receptive field: 1 + 12·(1+2+4+8) = **181 frames** (verified on CPU). There is no SE layer, so it is not
  global.
- PReLU everywhere follows the public code; the paper text says ReLU (`src/models/e_baseline.py:6`).

---

## 4. Every experiment

Inheritance: every config has `base:` (`src/common.py:48-60`). **Base defaults** are in `configs/base.yaml:2-42`:
- AdamW, lr 3e-4, wd 0.01, warmup 1, min_lr_ratio 0.01, grad_clip 5.0;
- label smoothing 0.0, dropout 0.2, mixup 0.4;
- aug: time_mask_max 15, flip 0.5;
- amp true, channels_last true, cudnn_benchmark true, 30 epochs, select best.

**The shared "full visual recipe"** (`configs/E1_full.yaml`, `E2_full.yaml`, `E3_full.yaml`, `E5_full.yaml`;
lines 3–16):
- split official, seed 1, 30 epochs, batch 32;
- **lr 6e-4**, **label smoothing 0.1**, dropout 0.2, wd 0.01, mixup 0.4;
- eval every epoch, select best, eval on val only, num_workers 2, cache_ram false.
- `src/full_check.py:18-19,48` enforces these values.

| Exp | Config chain | Differences from the shared recipe | Init checkpoint (`src/models/visual.py:16-18`) | Re-initialised | Run id |
|---|---|---|---|---|---|
| **E_Baseline** | `configs/E_Baseline.yaml` → base | Different model (`architecture: daou_vo_mstcn`) and trainer (`src/e_baseline.py`). lr **3e-4**, **no warmup** (`warmup_epochs 0`), **cosine to 0** (`min_lr_ratio 0`), **no grad clip**, **label smoothing 0**, mixup 0.4, dropout 0.2, flip 0.5, **no time mask**, **variable-length** train clips (`:14-26`) | none (random; Kaiming init, `src/models/e_baseline.py:96-101`) | everything | `E_Baseline_official_s1_full` |
| **E1** | `E1_full.yaml` → `E1.yaml` → base | `init: random`, `use_boundary: false` (`configs/E1.yaml:4-5`) | none (Ma et al.'s random init, `TP/model.py:185-209`) | everything | `E1_random_official_s1_full` |
| **E2** | `E2_full.yaml` → `E2.yaml` | `init: lrw_video`, no boundary (`configs/E2.yaml:4-5`) | `lrw_resnet18_dctcn_video.pth` | head only | `E2_lrw_video_official_s1_full` |
| **E2_c28** | `E2_c28_full.yaml` → E2_full | `aug.time_shift_max: 3` (`configs/E2_c28_full.yaml:7-8`); trained via `src.guarded_train` (`src/full_check.py:36`) | `..._video.pth` | head only | `E2_c28_official_s1_full` |
| **E3** | `E3_full.yaml` → `E3.yaml` | `init: lrw_boundary`, `use_boundary: true` (`configs/E3.yaml:4-5`) | `lrw_resnet18_dctcn_video_boundary.pth` | head only | `E3_lrw_boundary_official_s1_full` |
| **E3+C4** ("C4aug") | `E3_c4aug_full.yaml` → E3_full | `boundary_aug {p 0.5, p_fixed 0.5, jitter_sec 0.1, span [0.32869, 0.77690]}` + `aug.time_shift_max: 3` (`configs/E3_c4aug_full.yaml:10-12`) | `..._video_boundary.pth` | head only | `E3_lrw_boundary_official_s1_full_c4aug` (tag `full_c4aug`, `src/full_check.py:25`) |
| **E4** (audio teacher) | `E4_full.yaml` → `E4.yaml` → base | audio, `init: lrw_audio_boundary`, use_boundary true, **batch 64**, **lr 3e-4**, **label smoothing 0**, mixup 0.4, channels_last false (`configs/E4.yaml:4-9`). Run by `src.teacher` (`scripts/full_run.sh:36-37`) | `lrw_resnet18_dctcn_audio_boundary.pth` | head only | `E4_audio_teacher_official_s1_full` |
| **E5** | `E5_full.yaml` → `E5.yaml` → E3 | + `distill {teacher_logits: E4 full, alpha 0.5, T 4.0, teacher_seed 1}` (`configs/E5_full.yaml:18-22`) | `..._video_boundary.pth` | head only | `E5_lrw_boundary_kd_official_s1_full` |
| **E5b** | `E5b_c4_kd_full.yaml` → E5_full | + the C4 boundary_aug + time_shift 3 (`configs/E5b_c4_kd_full.yaml:9-11`); guarded | `..._video_boundary.pth` | head only | `E5b_c4_kd_official_s1_full` |
| **E3_c4aug_spk** | `E3_c4aug_speakerindep_full.yaml` → E3_c4aug_full | `split: speaker`, span from the **speaker-split train** rows [0.32513, 0.78000] (`configs/E3_c4aug_speakerindep_full.yaml:6-11`) | `..._video_boundary.pth` | head only | `E3_c4aug_speakerindep_speaker_s1_full` |
| E6_a03 / E6_a07 | `E6_a0*.yaml` → E5 | KD alpha 0.3 / 0.7 | – | – | **never run** (only in the unexecuted `scripts/run_full.sh:17-18`; no run folder) |

**"Head only", verified on CPU.** For each of the 3 checkpoints:
- I loaded it strictly into the 100-class model and compared all 752 tensors;
- only `tcn.tcn_output.weight/bias` differ (the checkpoint head is `(500, 1664)`);
- every other tensor, including BN running statistics, loads exactly. Nothing is frozen: there is no
  `requires_grad=False` in `src/` or `scripts/`, and `head_parameters()` (`src/models/visual.py:78`) is defined but
  never used. **The whole network is fine-tuned with one lr.**

**Pilots** (all E3-type unless stated; official split; val only; `HYPERPARAMS_LOG.md:86-377`):
- **Pilot A:** 20 % stratified subset (3,000 clips), 10 epochs: E1 / E2 / E3.
- **Pilot B:** E3, 8 epochs, one change at a time: lr ×0.5 / ×2, dropout 0.3, wd ×2, boundary off.
- **Pilot C** (laptop): C1 dropout 0.1, C2 seed 2, C3 boundary_aug, C4 boundary_aug + time shift (seeds 1, 2).
- **Pilot D:** 50 % subset (7,500 clips), 10 epochs: D1 reference, D2 lr 1.2e-3, D3 LS 0.1, D4 mixup off,
  D5 mixup 0.2, D6 seed 2 (stopped at epoch 3); plus TTA.

---

## 5. Training (shared trainer `src/train.py`)

| Item | What the code does | Ref |
|---|---|---|
| Optimiser | `torch.optim.AdamW(model.parameters(), lr, weight_decay, fused=True)`. **One param group**: weight decay applies to every parameter incl. BN weights and biases. SGD exists (momentum 0.9, wd 1e-4) but no full run uses it | `src/train.py:50-57`, `configs/base.yaml:16-20` |
| lr | 6e-4 for E1–E5b and the speaker run; 3e-4 for E4 and E_Baseline | `configs/*_full.yaml:7`, `configs/base.yaml:17` |
| Schedule | LambdaLR stepped **per optimiser step**: linear warmup `(s+1)/warm` for `warm = round(warmup_epochs·steps_per_epoch)` steps, then cosine from 1 down to `min_lr_ratio = 0.01` | `src/train.py:60-70,134-135`, `configs/base.yaml:21-22` |
| Steps | 467 steps/epoch (14,949 // 32, `drop_last=True`), so 14,010 steps in 30 epochs and 467 warmup steps; E4 233/epoch; speaker run 461/epoch | `runs/*/config.json` → `steps_per_epoch`; `src/data/dataset.py:236` |
| Weight decay | 0.01 | `configs/*_full.yaml:11` |
| Batch size | 32 (E4: 64), `grad_accum 1` | `configs/*_full.yaml:6`, `configs/E4.yaml:9`, `configs/base.yaml:14` |
| Epochs | 30, **no early stopping** | `configs/base.yaml:11`, `src/train.py:268` |
| Grad clipping | max-norm 5.0 after `scaler.unscale_` (E_Baseline: off) | `src/train.py:129-131`, `configs/base.yaml:23` |
| Mixup | α = 0.4. Per batch on the GPU: λ ~ Beta(0.4, 0.4) from the **main-process numpy RNG**, a random permutation (seeded CUDA generator); mixes frames, boundary vectors (so boundaries become fractional) and teacher logits with the same λ/permutation. Loss = λ·L(y_a) + (1−λ)·L(y_b). Train accuracy is logged as the λ-weighted hit rate on mixed inputs | `src/data/dataset.py:243-253`, `src/train.py:117,126,139` |
| Label smoothing | 0.1 in CE (`F.cross_entropy(label_smoothing=...)`); E4 / E_Baseline 0 | `src/losses.py:12-13`, `configs/E1_full.yaml:8` |
| Dropout | 0.2 inside every DC-TCN dense layer (2 per layer) | `src/models/visual.py:28`, `TP/models/densetcn.py:53,57` |
| Spatial aug | random 88×88 crop from 96×96 (same offset for all frames); horizontal flip p = 0.5 | `src/data/dataset.py:164-168` |
| Time mask | one mask of length `L = np.random.randint(0, 15)` (**0–14 frames**) at a random start, filled with the **mean of the normalised clip** | `src/data/dataset.py:173-178` |
| Boundary aug (C27; E3+C4, E5b, speaker run) | Train only. With prob p = 0.5 the boundary is rebuilt: with prob p_fixed = 0.5 from the **fixed mean train span**, else the true start/end each shifted by U(−0.1, +0.1) s (end ≥ start + 0.04). Same frame-centre rule on the clip's window grid. Net effect: **50 % true / 25 % mean span / 25 % jittered** | `src/data/dataset.py:119-126,198-208` |
| Time shift (C28; E2_c28, E3+C4, E5b, speaker run) | Train video only: s ~ U{−3..3}; output frame t shows window frame t−s, edges repeated; the boundary moves with the frames | `src/data/dataset.py:209-216` |
| Aug order | crop → flip → normalise → time mask (`_video`), then boundary aug, then time shift (on frames and boundary) | `src/data/dataset.py:194-218` |
| Audio aug (E4) | babble noise at SNR ∈ {−5,0,5,10,15,20 dB, clean}, then per-utterance normalisation; no time mask for audio | `src/data/dataset.py:133-135,181-192` |
| AMP | `torch.autocast("cuda", float16)` + `GradScaler`; losses computed in float32 | `src/train.py:118,234`, `src/losses.py:13,18-19` |
| Memory / speed flags | channels_last on the ResNet trunk (E4: off); cudnn.benchmark on; `deterministic: false` | `src/train.py:42-43`, `configs/base.yaml:9,37-38`, `src/common.py:94-95` |
| Seeds | `set_seed(1)`: python / numpy / torch / cuda. DataLoader generator seeded; workers reseeded from `torch.initial_seed()` (different per worker and epoch); CUDA generator for the mixup permutation. RNG state saved in `last.pt` and restored on resume. **Not bit-deterministic** (cudnn.benchmark, non-deterministic kernels) | `src/common.py:88-95`, `src/data/dataset.py:226-240`, `src/train.py:169,227,235,250,289-291` |
| Validation | every epoch on val, word-centred cache window + **true** boundary, centre crop, AMP | `src/train.py:226,276-280` |
| Best checkpoint | `best.pt` written when val top-1 **strictly exceeds** the best so far (ties keep the earlier epoch). The final evaluation reloads `best.pt` (`select: best`) | `src/train.py:285-288,315-318` |
| Checkpointing / resume | `last.pt` every epoch (model, optimiser, scaler, scheduler, RNG); `--resume`; full-run resume guarded by code/config/index hashes | `src/train.py:245-253,289-291`, `src/e1_full_check.py:59-82` |
| Divergence | stop if the train loss is not finite; E5b/E2_c28 also stop if best val < 20 % after epoch 8 | `src/train.py:274-275`, `src/guarded_train.py:69,99-105` |

**E_Baseline trainer differences** (`src/e_baseline.py`):
- **Variable-length clips:** a random crop around the window middle that always covers the word duration
  (`:130-136`); sorted and zero-padded per batch (`:150-153`); pooling masked by length (`src/models/e_baseline.py:80-84`).
- `drop_last=False` (`:250-251`).
- The scheduler steps only if the AMP scale did not drop (`:206-210`).
- No warmup; cosine to 0 (`configs/E_Baseline.yaml:17-18`).
- Shuffle reseeded per epoch with `seed + ep − 1` (`:287`).
- Mixup permutes the padded clips but keeps each slot's own length mask (`:198`).
- Validation uses the fixed 29-frame window (`:252-253`).

---

## 6. Audio teacher (E4) and distillation (E5 / E5b)

### 6.1 E4 teacher
- **Input features: the raw waveform**, not MFCC or a spectrogram:
  - 16 kHz mono (ffmpeg, `scripts/preprocess_lrwar.py:56`), 18,560 samples over the same 29-frame window
    (`src/data/windowing.py:36-44`);
  - per-utterance normalised; babble noise in training (`src/data/dataset.py:181-192`).
- The teacher **also gets the true boundary** (audio+boundary checkpoint, `configs/E4.yaml:5-6`).
- Architecture: 1-D ResNet-18 + the same DC-TCN + `Linear(1664, 100)`, 44,548,836 params (§3.6).
- Training (`configs/E4.yaml`, `configs/E4_full.yaml`): official train, 30 epochs, batch 64, AdamW lr 3e-4, wd 0.01,
  warmup 1 + cosine, mixup 0.4, **no label smoothing** (to keep the targets soft, `configs/E4_full.yaml:3-4`), grad
  clip 5, AMP, best on val.
- Result: best epoch 15, val top-1 99.63 % (`runs/E4_audio_teacher_official_s1_full/summary.json`).
- **Logits:** `src.teacher` reloads `best.pt` and predicts every **official train** clip (eval mode, clean audio, AMP)
  → `teacher_logits.npy` float32 `[18683, 100]`, NaN for val/test rows (`src/teacher.py:206-213,241-250,267`).
  - Teacher top-1 on its own training clips: 99.91 % (`runs/E4_audio_teacher_official_s1_full/teacher_logits_info.json`).
  - Not cross-fitted (`crossfit: false`, same file); `--crossfit` exists but was not used (`src/teacher.py:251-265`).
- Guards: the file must have targets for exactly the train rows (`src/full_check.py:143-156`) and a sha256 starting
  `e579684f5123` (`src/full_check.py:47,160-163`).
- The teacher is **not** test-evaluated: `eval_test` refuses non-video models (`src/eval_test.py:69-70`).

### 6.2 Distillation loss (exact)
Per sample (`src/losses.py:16-27`):

```
L = (1 − a)·CE_ls(z_s, y) + a · T² · KL( softmax(z_t / T) || softmax(z_s / T) )
```

- **alpha a = 0.5, T = 4.0** (`configs/E5_full.yaml:21-22`).
- **T² scaling is used:** `* (T * T)` (`src/losses.py:20`).
- Label smoothing (0.1) applies to the CE term only (`src/losses.py:24`; `HYPERPARAMS_LOG.md:173-174`).
- KL direction: teacher distribution as target: `F.kl_div(log p_s, log p_t, log_target=True)` = KL(p_t || p_s)
  (`src/losses.py:18-20`).
- Clips without a teacher target (NaN) get a = 0 via `mask` (`src/losses.py:26`, `src/train.py:121-124`). All train
  clips have targets (14,949 / 14,949; `teacher_logits_info.json`).
- **With mixup:** `loss = λ·distill(z, t_a, y_a) + (1−λ)·distill(z, t_b, y_b)`. The student sees the mixed clip;
  the two KD terms use each source clip's own teacher logits (`src/train.py:116-124`).
- Teacher logits are looked up by cache row (`teacher[idx]`, `src/train.py:116`), so a time-shifted or
  boundary-augmented clip keeps its own target (`configs/E5b_c4_kd_full.yaml:3-5`).
- Softness: mean teacher top probability 0.996 at T = 1 and 0.163 at T = 4 (`HYPERPARAMS_LOG.md:478-480`).

---

## 7. Evaluation

### 7.1 Conditions (`src/eval_test.py:39-41`, windows from `src/data/build_eval_windows.py`)

| Condition | Window (frames) | Boundary input (boundary models) | Models without a boundary input |
|---|---|---|---|
| `with_timestamps` | the training-cache window: 29 frames centred on the **annotated** word centre | **true** annotated boundary | same window (so timestamps still place the window) |
| `avg_span` | the same timestamp-placed 29-frame window | **average span**: one fixed (start, end) = mean over the run's split's TRAIN clips (official 0.32869–0.77690 s; speaker 0.32513–0.78000 s), applied in the window's absolute time grid (`build_eval_windows.py:292-293,318`) | not run |
| `no_timestamps` | **full clip**: every 25 fps frame, T = round(duration·25) = 29–32, from t = 0 (`build_eval_windows.py:327-335`), batched by length, no padding (`src/eval_windows.py:67-72`) | the **same average span on the full-clip grid**: frames k with (k+0.5)/25 ∈ [0.3287, 0.7769), i.e. **frames 8–18 (11 frames) for every clip** (computed from `build_eval_windows.py:253-258`; the speaker span also gives 8–18). **Not zeros** | full clip, no boundary |

- All conditions use the 88×88 centre crop, the LRW normalisation and AMP fp16 (`src/eval_windows.py:69-77`).
- `best.pt` only (`src/eval_test.py:89-95`).
- All-zero boundaries were tried in the pilots and collapse plain boundary models to 5–31 %
  (`HYPERPARAMS_LOG.md:279-280,525`). That is why "no timestamps" uses the average span, not zeros.

### 7.2 Metrics
Computed in `src/evaluate.py:74-99` and written by `:102-128`:
- top-1, top-5;
- macro precision / recall / F1 (sklearn, `zero_division=0`);
- the sklearn classification report;
- confusion matrix (CSV + row-normalised PNG);
- per-word accuracy;
- the 20 most confused symmetric pairs;
- `predictions.npz` (logits, labels, cache rows).

### 7.3 Test-once ledger
- `--split` is required; `--dry_run` only with `--split val` (`src/eval_test.py:191,198-199`).
- Existing results for a run + condition stop the whole call unless `--force` (`src/eval_test.py:72-75`).
- Every test evaluation is appended to `runs/test_eval_ledger.csv`: date, run, condition, best.pt sha256, epoch, n,
  top-1, forced (`src/eval_test.py:112-118`).
- **Ledger contents:** 23 rows, all `forced=False`:
  - the 8 official models on 2026-12-21 13:09–13:12;
  - the speaker run on 17:56 (`runs/test_eval_ledger.csv:2-24`).
- The checkpoint is always the run's own best-on-val `best.pt`.

### 7.4 Significance (p-values)
`src/eval_test.py --compare A B` (`:152-186`):
- First it checks that both runs were scored on the **same clips with the same labels** (`:161-163`).
- **Exact McNemar:** n10 = clips only A gets right, n01 = clips only B gets right; two-sided
  `scipy.stats.binomtest(n10, n10+n01, 0.5)` (`:165-167`).
- **Paired bootstrap 95 % CI:** 10,000 resamples of clips with replacement (seed 0), percentile CI for each model's
  top-1 and for their difference (`:168-174`).
- One test per condition; **no multiple-comparison correction** (about 25 comparisons on test, §10).
- Results: `reports/results/final_eval/compare_*_{test,val_dryrun}.csv/json`.

### 7.5 TTA
- `--tta {none, flip, crops5, flip_crops5}` averages softmax over views (`src/evaluate.py:38-66`).
- Used only on Pilot D1 val (`HYPERPARAMS_LOG.md:366-368`); **no reported test number uses TTA**.

---

## 8. Hyperparameter sweep and K-fold CV

### 8.1 Sweep
- **Design** (`configs/sweep.yaml:1-12`, `src/sweep.py:22-32`): OFAT around E2, 8 epochs: lr {1e-4, 3e-4, 1e-3},
  batch {16, 32}, dropout {0.2, 0.5}, optimiser {AdamW, SGD at lr 1e-2}, label smoothing {0, 0.1}.
- **Status: never run for real.** Only a smoke test exists: 300 clips, 1 epoch, 2 of the 7 runs ("default" 1.33 %,
  "optimizer=sgd" 0 %) (`runs/sweep_sub300/sweep_results.csv:2-3`). These are not results.
- **The actual hyperparameter search was Pilots A–D** (`HYPERPARAMS_LOG.md:125-377`). They chose:
  - lr 6e-4 (Pilot B lr×2 +1.76 pp);
  - label smoothing 0.1 (D3 +0.53 pp, "at the edge of noise");
  - keep dropout 0.2, wd 0.01, mixup 0.4.
- **MISMATCH:** `HYPERPARAMS_LOG.md:27-28` says LS 0.1 / dropout 0.5 "is tested in the sweep". The sweep never ran;
  LS was tested in Pilot D3 and dropout 0.5 was never tested (Pilot B tried 0.3, Pilot C 0.1).

### 8.2 K-fold CV (the C4 recipe)
How the C4 CV is run (`scripts/cv_c4aug.sh:16-28`, `src/cv.py`):

| Item | Value | Ref |
|---|---|---|
| Model / recipe | E3+C4 (`configs/E3_c4aug_full.yaml`, `--set name=E3_c4aug`): boundary input, C27 + C28, seed 1, lr 6e-4, LS 0.1, mixup 0.4, bs 32 | `scripts/cv_c4aug.sh:16` |
| Pool | official **train + val** = 16,822 clips; official test never used | `src/cv.py:83-84` |
| K | 5 | `configs/cv.yaml:2` |
| Epochs per fold | **12** (not 30): warmup 1 + cosine over 12 | `configs/cv.yaml:3`, `src/cv.py:146` |
| Fold construction | `--group_by speaker_balanced`: whole speaker clusters, largest first, each into the fold whose per-word counts stay closest (sum of squared deviations) to 1/K. Deterministic. **Grouped by speaker and approximately stratified by word**; not sklearn's StratifiedKFold | `src/cv.py:107-110,215-228` |
| Disjointness | asserted: no cluster on both sides of any fold | `src/cv.py:119-122` |
| Fold sizes | held-out 3,279 / 3,322 / 3,399 / 3,380 / 3,442 clips; 13–48, 20–49, 17–52, 4–51, 21–69 clips/word; all 100 words in each | `HYPERPARAMS_LOG.md:895-905` |
| Selection | `--select best --keep_best`: best epoch chosen **on the held-out fold itself** (optimistic) | `src/cv.py:68-69`, `scripts/cv_c4aug.sh:16` |
| Span | `--fold_span`: C27 span and average-span conditions from the fold's TRAIN rows | `src/cv.py:150-154,231-235` |
| Scoring | 3 conditions (`with_timestamps`, `avg_span`, `no_timestamps`) → `eval_heldout_<cond>/`; mean ± sample std (ddof 1) of top-1/top-5/macro P/R/F1; pooled confusion matrices; bar chart | `src/cv.py:49-50,238-300` |
| Resume | per-epoch `last.pt`, finished folds skipped, scoring-only re-entry | `src/cv.py:155-165` |

- **Status: done** (Colab T4, 36–40 min per fold, 0 resumes). Results are in `runs/cv_E3_c4aug_spkbal_k5/` and
  `runs/cv_E3_c4aug_spkbal_k5_official_s1_f0..f4/`. Every check was recomputed on CPU from the saved files
  (`HYPERPARAMS_LOG.md`, final entry).
- **Held-out top-1, mean ± std over 5 folds:**
  - true boundary **89.48 ± 2.61**;
  - average span 86.64 ± 2.40;
  - no timestamps **86.36 ± 2.42**.
- **Per fold:** 91.74 / 90.82 / 85.44 / 91.09 / 88.29 with the true boundary; 88.50 / 87.27 / 82.79 / 88.22 / 85.04
  without timestamps (`runs/cv_E3_c4aug_spkbal_k5/cv_summary.csv`).
- **Paired condition tests (pooled clips):**
  - true boundary vs no timestamps: +3.11 pp, McNemar p = 3e-71, same sign in all folds;
  - average span vs full clip: +0.27 pp, p = 0.013, mixed sign across folds.
- **Best-on-held-out optimism:** +0.13 pp (last-epoch mean 89.34).
- **Per-cluster accuracy** ranges 81.3–94.0 %. Cluster 2 (= the speaker-split test cluster) scores 82.6 %, so that
  test speaker is a hard one.
- The only CV folders locally are old **smoke tests**: E2, K = 2, 600 clips, 1 epoch, top-1 4.67 / 4.33 %
  (`runs/cv_E2_lrw_video_strat_k2_sub600/cv_summary.json`; also a `_spk_` variant). Not results.
- **MISMATCH (stale comments):** `configs/cv.yaml:1` ("Stratified K-fold … last-epoch model"),
  `configs/base.yaml:12` ("last for CV folds") and `src/cv.py:1,10-11` describe the old C35 plan. The run actually
  launched uses speaker-balanced folds and best-on-held-out selection (`scripts/cv_c4aug.sh:16-17`;
  `HYPERPARAMS_LOG.md:885-909`). The code defaults are the old ones; the script passes the new flags.

---

## 9. Results (every number found; % top-1 unless stated)

### 9.1 Main table: official split, seed 1, best.pt
- Val n = 1,873, from `reports/results/final_eval/summary_val_dryrun.csv`. Val was also used for epoch selection, so
  it is optimistic.
- Test n = 1,861, from `reports/results/final_eval/summary_test.csv:2-21` = the ledger.
- "with / avg / no" = with timestamps / average span / no timestamps.

| Model | best ep | Val with / avg / no | Test with / avg / no | Test top-5 (with) | Test macro-F1 (with / no) |
|---|---:|---|---|---:|---|
| E_Baseline (Daou VO, 30 ep) | 27 | 85.26 / – / 83.40 | 83.88 / – / 82.05 | 95.43 | 82.58 / 80.55 |
| E1 random | 30 | 88.57 / – / 87.29 | 86.51 / – / 85.49 | 96.88 | 86.10 / 84.90 |
| E2 LRW video | 29 | 94.18 / – / 92.10 | 92.91 / – / 89.90 | 98.23 | 92.67 / 89.54 |
| E2_c28 (+shift) | 30 | 94.07 / – / 92.95 | 93.28 / – / 91.35 | 98.39 | 93.04 / 90.95 |
| E3 (+boundary) | 28 | 96.16 / 86.76 / 88.20 | 94.95 / 85.98 / 86.78 | 99.03 | 94.87 / 84.92 |
| E3+C4 | 26 | 95.57 / 94.23 / 93.97 | 93.77 / 92.15 / 91.72 | 98.93 | 93.69 / 91.41 |
| E5 (E3+KD) | 26 | **96.58** / 86.55 / 87.56 | **95.06** / 85.44 / 86.35 | 98.93 | 95.04 / 84.59 |
| E5b (C4+KD) | 26 | 95.68 / 94.66 / **94.13** | 94.20 / 92.48 / **92.48** | 99.03 | 94.22 / 92.31 |
| E4 audio teacher | 15 | 99.63 (val, true boundary) | not evaluated (video-only tool) | – | – |
| Daou et al. 2025 (paper) | – | – | **85.85** (official test; 2000 epochs) | – | – |

Sources for the reference rows:
- E4: `runs/E4_audio_teacher_official_s1_full/summary.json`.
- Daou: `README.md:5`, `configs/E_Baseline.yaml:1-2`, `src/report_plots.py:105`.

### 9.2 Speaker-independent split (E3_c4aug_spk, seed 1; best.pt = epoch 22)
Sources: `reports/results/final_eval/summary_val.csv:2-4` (val, n = 1,818), `summary_test.csv:22-24` (test,
n = 2,104, one cluster).

| Condition | Val top-1 / top-5 / F1 | Test top-1 / top-5 / macro P / R / F1 |
|---|---|---|
| with timestamps | 89.05 / 97.96 / 88.59 | **81.84** / 94.77 / 85.00 / 81.69 / 81.34 |
| average span | 85.86 / 96.70 / 85.28 | 77.71 / 93.06 / 81.09 / 77.79 / 77.17 |
| no timestamps | 85.20 / 96.53 / 84.67 | **77.80** / 92.59 / 81.85 / 77.85 / 77.25 |

- **Lost Colab model (epoch 28)**, numbers that survive only in the notebook console: val 89.16 / 86.41 / 85.75
  (`HYPERPARAMS_LOG.md:968-974`; `reports/results/E3_c4aug_speakerindep_speaker_s1_full/from_colab_notebook/`).
  That model's files were lost when Drive was full (`HYPERPARAMS_LOG.md:948-956`).
- Training curve: epochs 1–23 on the Colab T4, 24–30 on the RTX 4060 after a resume
  (`runs/E3_c4aug_speakerindep_speaker_s1_full/train_log.csv`; best 89.05 at epoch 22).

### 9.3 Paired tests on official TEST
Source: `reports/results/final_eval/compare_*_test.csv`; exact McNemar p, bootstrap 95 % CI of the difference.

| Comparison | Condition | Δ pp [95 % CI] | only A / only B | p |
|---|---|---|---|---|
| E1 vs Baseline | with / no ts | +2.63 [+1.24, +4.03] / +3.44 | 116/67, 130/66 | 3.6e-4 / 5.7e-6 |
| E2 vs E1 (LRW init) | with / no | +6.39 [+5.05, +7.74] / +4.41 | 145/26, 126/44 | 3.1e-21 / 2.3e-10 |
| E3 vs E2 (boundary) | with | +2.04 [+1.07, +3.01] | 64/26 | 7.7e-5 |
| E3 vs E2 | **no ts** | **−3.12** [−4.57, −1.67] | 65/123 | 2.8e-5 |
| E5 vs E3 (KD) | with / avg / no | +0.11 / −0.54 / −0.43 | 28/26, 41/51, 39/47 | 0.89 / 0.35 / 0.45 |
| C4 vs E3 | with | −1.18 [−2.04, −0.32] | 24/46 | 0.012 |
| C4 vs E3 | avg / no | +6.18 / **+4.94** [+3.60, +6.34] | 145/30, 131/39 | 2.8e-19 / 7.9e-13 |
| C4 vs E2 | with / no | +0.86 / **+1.83** [+0.75, +2.96] | 49/33, 72/38 | 0.097 / 0.0015 |
| C4 vs E2_c28 | with / no | +0.48 / +0.38 | 40/31, 50/43 | 0.34 / 0.53 |
| E2_c28 vs E2 | with / no | +0.38 / **+1.45** [+0.43, +2.53] | 40/33, 65/38 | 0.48 / 0.010 |
| E5b vs C4 | with / avg / no | +0.43 / +0.32 / +0.75 | 30/22, 35/29, 40/26 | 0.33 / 0.53 / 0.11 |
| E5b vs E2_c28 | with / no | +0.91 [0.00, +1.88] / +1.13 [0.00, +2.26] | 49/32, 66/45 | 0.075 / 0.057 |

Val dry-run comparisons (`compare_*_val_dryrun.csv`):
- C4 vs E2: +1.39 (p 0.0013) with timestamps, +1.87 (p 0.0009) without.
- E5 vs E3: +0.43 (p 0.27).
- E5b vs C4: +0.11 / +0.43 / +0.16 (p 0.87 / 0.37 / 0.79).
- E2_c28 vs E2: −0.11 (p 0.90) / +0.85 (p 0.12).
- E5b vs E5: −0.91 (p 0.024) with timestamps, +6.57 (p 1.9e-22) without.

### 9.4 Pilot numbers (val; best val top-1 at epoch)

| Run | Value | Source |
|---|---|---|
| Pilot A (20 %, 10 ep): E3 / E2 / E1 | 86.12 / 79.07 / 4.38 | E2/E3: `runs/pilot/*_pilotA/summary.json`; **E1: log only** (`HYPERPARAMS_LOG.md:136-138`) |
| Pilot B (8 ep): base / lr2 / boundary_off / wd2 / dropout0.3 / lr0.5 | 85.00 / 86.76 / 80.19 / 84.89 / 83.72 / 78.70 | base, lr2, boundary_off: `runs/pilot/*_pilotB_*/summary.json`; **wd2 / dropout0.3 / lr0.5: log only** (`HYPERPARAMS_LOG.md:145-152`) |
| Pilot C: C1 / C2 / C3 / C4 s1 / C4 s2 | 86.97 / 86.17 / 85.48 / 86.01 / 85.37 | `runs/pilot/*_pilotC*/summary.json` |
| Pilot D (50 %): D1 / D2 / D3 / D4 / D5 / D6 (3 ep) | 92.95 / 92.74 / 93.49 / 92.58 / 92.69 / 85.26 | `reports/pilot/pilot_D_runs.csv:2-7` |
| Speed test (2 ep): baseline s1 / both flags / baseline s2 | 60.60 / 60.44 / 56.75 | `runs/pilot/*speed*/summary.json` |
| TTA on D1: none / flip / crops5 / flip_crops5 | 92.95 / 92.85 / 93.17 / 93.27 | `HYPERPARAMS_LOG.md:366-368` |

### 9.5 Missing or inconsistent items (flagged)
1. **E1 and E_Baseline:** only `best.pt` + `config.json` locally; no `train_log.csv` or `summary.json`
   (`ls runs/E1_random_official_s1_full`, `runs/E_Baseline_official_s1_full`), so their curves cannot be re-derived.
   **E2** has no top-level summary/train_log; they are only inside its results zip (`HYPERPARAMS_LOG.md:537-539`).
2. **Pilot A E1** and **Pilot B wd2 / dropout0.3 / lr0.5** run folders are not in the repo; their numbers come only
   from the log. `reports/pilot/pilot_summary.md`, cited at `HYPERPARAMS_LOG.md:125`, does not exist.
3. **E3 seed 2** was planned twice (`HYPERPARAMS_LOG.md:388-389,410`) but no run exists. **Every model is one seed.**
4. **Speaker-run one-clip difference:** `summary.json` says val 89.11 (`train_run`'s own eval), `eval_test` 89.05.
   One clip (cache row 18349) has an fp16 logit tie, explained at `HYPERPARAMS_LOG.md:1039-1042`. Quote 89.05.
5. **Speaker run `config.json` env:** shows the laptop (RTX 4060, torch 2.5.1) because the resume rewrote it.
   Epochs 1–23 ran on a Colab T4 with torch 2.14.1 (other runs' `config.json` → `env.torch`; resume recorded in
   `resumed`).
6. **E5b avg_span = no_timestamps test top-1 (92.4772 % both):** checked; it is a coincidence (26 predictions
   differ, both get 1,721/1,861 right; from the two `predictions.npz`).
7. **976 vs 910** non-25 fps clips: see §2.3 (different denominators).
8. **Time-mask wording:** `src/data/dataset.py:5` and `configs/base.yaml:29` say "up to 15 frames / 0.6 s", but the
   code draws 0–14 (`src/data/dataset.py:174`). `HYPERPARAMS_LOG.md:20` (U[0,15)) matches the code.
9. **Pilot vs full E1:** the log concludes "E1 learns almost nothing… LRW init is essential" (`HYPERPARAMS_LOG.md:157-159`,
   4.38 % at 20 %/10 ep). The full E1 reaches 88.57 val / 86.51 test with lr 6e-4 + LS 0.1 / 30 ep / 100 % data.
   LRW init is worth +6.4 pp on test (§9.3), not the difference between learning and not learning.
10. **Stale docs:** `README.md:7` ("no model trained"), `README_SETUP.md:92` (pre-filter speaker counts), the CV
    comments (§8.2), and the sweep claim (§8.1).

---

## 10. Caveats, limitations, and what an examiner could poke at

1. **Oracle timestamps.**
   - "With timestamps" uses the **annotated** word start/end twice: to centre the 29-frame window and as the
     boundary input (§7.1).
   - Even models with no boundary input (E1/E2/Baseline) get timestamp-centred windows in that condition.
   - The best test numbers (E5 95.06, E3 94.95) depend on that oracle. Without it, plain E3 drops to 86.78 and is
     significantly worse than E2 (−3.12 pp, p = 2.8e-5).
   - **Defensible numbers for real use** are the `no_timestamps` ones: E5b 92.48, C4 91.72, E2_c28 91.35.
2. **"No timestamps" still leans on the dataset.**
   - LRW-AR clips are already cut to about 1.2 s around the word (T = 29–32 frames).
   - The average span comes from training annotations, applied as frames 8–18 for every clip (§7.1).
   - So it means "no per-clip timestamps", not unsegmented video. The app now uses exactly this protocol; on clips
     longer than 32 frames it falls back to a clip-centred window and flags that as not evaluated
     (`app/services/preprocessing.py:251`).
3. **The comparison with Daou et al. (85.85 %).**
   - Same official split and the same "exactly once" filter (`HYPERPARAMS_LOG.md:17`).
   - But Daou is a different paper's pipeline (2000 epochs). Our 30-epoch reproduction gets 83.88 %.
   - Our gain is mostly English LRW pretraining (+6.4 pp) plus the recipe, and the with-timestamps number uses
     oracle timestamps.
   - **UNKNOWN** whether Daou's 85.85 uses the annotation times in the same way (not in the repo).
4. **Speaker leakage in the official split.**
   - Official train/val/test share speakers. On the speaker split the same C4 recipe falls from 93.77 → 81.84 % test
     with timestamps, and from 91.72 → 77.80 % without (§9.1–9.2).
   - The official-split numbers therefore include a speaker-familiarity benefit of roughly 12–14 pp. That gap is not a
     paired comparison (different clips).
5. **The speaker split is approximate.**
   - Clusters come from face embeddings, not real IDs: 36 clusters, sizes 3,288 → 1, some merge several people
     (`README.md:48-50`).
   - Splitting one person into two clusters could leak; this is mitigated only by the 0.552 cosine margin.
   - **Test = one cluster** (2,104 clips) and val = three. So speaker-split scores are effectively 1–3 samples of
     "a new speaker", with unknown between-speaker variance; val→test fell 7.2 pp.
   - The README says val/test contain only male presenters (`README.md:49-50`).
6. **One seed per model.**
   - The CIs and McNemar tests cover test-set sampling only, not training variance.
   - The only seed-noise estimate is from pilots: 0.59 pp at 20 % data (`HYPERPARAMS_LOG.md:265`).
   - Small gaps (E5 vs E3 +0.11; E5b vs C4 +0.43–0.75) are not distinguishable.
7. **Multiple comparisons.** About 25 McNemar tests on test (§9.3) with no correction. With Bonferroni over 25 tests
   (α = 0.002), E2_c28 vs E2 no-ts (p = 0.010) and C4 vs E3 with-ts (p = 0.012) would not survive. The large effects
   (LRW init, boundary, C4 without timestamps) would.
8. **Selection on val.**
   - Val numbers are best-epoch-on-val, so optimistic; the val→test drop is 0.8–2.1 pp (`HYPERPARAMS_LOG.md:826-827`).
   - All recipe choices were made on official val.
   - Test was scored once (ledger, no forced reruns), but all 8 models were scored together. Naming "the best model"
     from the test table is itself a mild selection on test.
   - CV selects the epoch on the held-out fold (optimistic, `HYPERPARAMS_LOG.md:906-909`).
9. **Near-duplicates.** The audit found 1,253 cross-split visual near-duplicate *candidate* pairs (cheap
   fingerprint; only 4 with the same word) and 0 exact duplicates (`reports/audit/audit_report.md:71-76`). They were
   not removed or inspected further: possible leakage via the same studio shots.
10. **Filtered test set.** 129 official test clips (6.5 %) with zero or multiple target-word occurrences are excluded
    (§2.6), so scores are on the "clean" subset, as in the official loader.
11. **KD design.**
    - The teacher (99.63 % val) is trained and evaluated on the same train clips it labels (no cross-fit), and also
      uses the true boundary.
    - KD gave no significant gain (E5 vs E3 p = 0.89 test; E5b vs C4 p ≥ 0.11).
    - The ±3-frame shift does not move the per-clip audio target (`configs/E5b_c4_kd_full.yaml:3-5`).
12. **Budget, hardware, reproducibility.**
    - 30 epochs; several curves were still rising (E2, E2_c28: best at epoch 29–30).
    - Runs are not bit-deterministic (cudnn.benchmark).
    - The speaker run was resumed across GPUs and torch versions; its final model is the Colab epoch-22 checkpoint.
13. **Preprocessing choices an examiner may question.**
    - Normalisation uses LRW, not LRW-AR, statistics.
    - Horizontal flip is used for lip videos.
    - Grayscale only.
    - Mixup makes the boundary input fractional during training.
    - Weight decay is applied to BN and bias parameters.
    - One `transition0` layer uses PReLU inside an otherwise Swish network (inherited from Ma et al.).
14. **Pilots on subsets.** Hyperparameters were chosen on 20 % / 50 % subsets with 8–10 epochs, one seed each, and
    most differences are within noise (`HYPERPARAMS_LOG.md:265-270,361-362`). The OFAT sweep in the plan never ran.
15. **App.** The "app model" (E3+C4) is not wired into the app, and no model has real inference enabled (§1).

---

*Not done (by request):* no code was changed, no training was started, and nothing ran on the GPU (all checks ran on
CPU with the GPU hidden). The only file created in the repo is this `VIVA_BRIEF.md`; scratch scripts live in the
session scratchpad.
