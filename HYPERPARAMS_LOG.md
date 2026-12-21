# Hyperparameter & training-change log

Every training setting, where it came from, and **every change with its reason**. Newest changes at the
bottom of section 2. Numbers quoted as evidence come from logged runs/benchmarks (path given).
Rule: no change to a training setting goes into `configs/` without an entry here.

## 1. Starting configuration (`configs/base.yaml`) and why

| setting | value | source / why |
|---|---|---|
| architecture | ResNet-18 (3-D frontend) + DC-TCN, swish | the released LRW models (Ma et al.), so their checkpoints load with `strict=True` |
| DC-TCN | blocks [3,3,3,3], growth 384, kernels {3,5,7}, dilations {1,2,5}, reduced 512, SE on | `configs/lrw_resnet18_dctcn(_boundary).json` of the released checkpoints; must match to load them |
| head | new `Linear(1664, 100)`, PyTorch default init | 100 LRW-AR words; only the 500-way LRW head is replaced |
| input window | 29 frames @ 25 fps, centred on the word | the released models were trained on 29-frame LRW clips; user requirement |
| frame-rate fix | 910 kept clips at 29.97/30/23.98 fps resampled to 25 fps by timestamp (nearest frame) | user requirement; keeps 1 frame = 40 ms so boundaries/audio line up |
| padding | edge frames repeated when the window leaves the clip (6,792 clips, ~2 frames each) | words sit ~0.04 s before clip centre, so a centred 29-frame window often starts 1-2 frames early |
| clip filter | keep only clips whose CSV has the target word exactly once: 18,683 kept, 1,279 dropped | replicates the official LRW-AR loader (comparability with Daou et al.) |
| crop / normalise | random 88x88 crop (train), centre crop (eval); (x/255 - 0.421)/0.165 | Ma et al.'s LRW pipeline = what the checkpoints expect |
| flip | horizontal, p = 0.5 | Ma et al. |
| time mask | 1 mask, length U[0,15) frames (<=0.6 s), filled with clip mean | Ma et al. (`TimeMask(T=0.6*25, n_mask=1)`) |
| mixup | alpha = 0.4, mixes inputs, boundaries and teacher targets with the same lambda | Ma et al. default (`--alpha 0.4`) |
| optimizer | AdamW, lr 3e-4, weight decay 1e-2 | Ma et al. defaults (`--optimizer adamw --lr 3e-4`, wd 1e-2) |
| schedule | 1 warm-up epoch (linear), cosine to 1 % of lr, stepped per optimizer step | Ma et al. use cosine; warm-up added because a new random head on a pretrained trunk gives large early gradients |
| batch size | 32 | Ma et al. default; confirmed best on this GPU (Phase 0, below) |
| epochs | 30, no early stopping, model = best val top-1 | user requirement (fixed budget for fair comparison) |
| grad clip | max-norm 5.0 | safety under AMP + new head; not in Ma et al. |
| label smoothing | 0.0 | Ma et al. use plain CE; 0.1 is tested in the sweep |
| dropout | 0.2 (DC-TCN) | released models' value; 0.5 is tested in the sweep |
| precision | AMP fp16 autocast + GradScaler, channels_last trunk | user requirement (speed / memory) |
| seed | 1 | fixed; logged in every `runs/<id>/config.json` |
| KD (E5) | alpha 0.5, T 4 | user specification; E6 tests alpha 0.3 / 0.7 |
| audio teacher aug | babble noise at SNR in {-5,0,5,10,15,20 dB, clean}, per-utterance normalisation | Ma et al. audio pipeline |

## 1b. Earlier changes (data / preprocessing / splits, made before any training) and why

These were made in the setup sessions and change what the models are trained and evaluated on.

| # | change | old -> new | why / evidence |
|---|---|---|---|
| P1 | mouth-crop wrapper (`src/mouth_crop.py`) instead of running the official script | official `run_generate_training_data.py` -> wrapper reusing its functions | official script crashes on frames with no face (`predictor(gray, None)`), imports mediapipe, and uses `cp` (absent on Windows). Crop maths unchanged (5-frame smoothing, mean-face warp, 96x96, landmarks 48:68) |
| P2 | frames without a detected face are interpolated | crash -> linear interpolation of landmarks | same logic as the repo's `landmarks_interpolate`; in practice 0 clips needed it (all frames had a face) |
| P3 | dlib detector upsampling kept at 1 | (considered 0 for speed) -> 1 | faithful to the official config; 0 failures over 19,962 clips |
| P4 | boundary vectors use the real annotated start/end | Ma et al.: centred interval from duration only -> annotated times | LRW-AR words are not exactly centred; we have the times, so use them. Frame i is "1" if its centre (i+0.5)/fps is inside [start, end) |
| P5 | boundary vectors use each clip's real fps | fixed 25 fps -> per-clip fps (audit found 976 non-25 fps clips) | a 30 fps clip at 25 fps would put the word in the wrong frames. Superseded for training by the 25 fps resampled windows (section 1) |
| P6 | speaker embeddings from tight face crops | whole 256x256 frame -> face box from the saved dlib landmarks (x1.35 margin) | whole-frame clusters merged many different anchors (studio background dominated); see `reports/speakers_fullframe_v1/` vs `reports/speakers/` |
| P7 | speaker clustering: KMeans(300) -> average-linkage (cosine), threshold 0.52 -> 36 clusters | target ~36 (user) | 36 = number of speakers reported for LRW-AR. Known weakness: very unbalanced (3,288 ... 1 clips), several clusters merge people |
| P8 | speaker-independent split search also maximises the embedding distance between val/test and train clusters; clusters < 100 clips stay in train | word coverage only -> coverage + separation (min cosine distance 0.552) | merging people is safe (they stay together), splitting one person across clusters is the leakage risk, so prefer val/test clusters far from every train cluster |
| P9 | audit: audio check fixed | 6 clips reported "no audio" -> 0 (all have AAC audio) | ffprobe JSON parsing failed intermittently and was counted as "no audio"; now CSV output + retries, and a probe error is never counted as missing audio |
| P10 | truncated files regenerated | 10 `.npz` + 7 `.wav` corrupt after a killed run -> regenerated | found by re-reading every file; `preprocess_lrwar.py` is resumable |
| P11 | training cache of fixed 29-frame windows (`src/data/build_cache.py`) | per-sample resampling at load time -> once, into a memmap | same result as resampling "at load time", but done once (38 s) so data loading never limits the GPU; audio (29 x 640 samples) and boundaries use the identical window |
| P13 | `--set` overrides accept path templates | `{runs_root}/...` was parsed as a YAML mapping and crashed -> kept as a string | needed to point E5 at a specific teacher-logits file (found in the Phase-0 smoke test) |
| P12 | smoke-test bug fixed in `train.py` | `--subset` drew a different random val subset for the final evaluation than for the per-epoch val | made both use the same clips, so the two val numbers are comparable |

## 2. Changes (chronological)

### 2026-12-19 - Phase 0 benchmark decisions (no training run yet)

**C1. Visual batch size stays 32 (64 rejected).**
- Evidence: `runs/benchmark/E2_lrw_video/benchmark.csv`. bs 64 reserves 8.5-8.9 GB on the 8 GB RTX 4060, so Windows spills into
  shared system memory; steps became erratic (1.1-10.7 s). bs 16 and 32 cost the same per clip (~18.7 ms).
- Why: no speed gain possible above 32, 64 is unsafe; 32 is also Ma et al.'s value.

**C2. Visual data loading: num_workers 4, cache_ram off -> on (now the default in `configs/base.yaml`).**
- Evidence: same file. bs 32: 0.537 s/step, GPU util 92 % (best of the grid); workers 0 adds ~6 % data time.
- Why: training is GPU-bound; 4 workers remove the data wait. RAM cache costs ~4 GB of 31.6 GB.

**C3. AdamW switched to the fused implementation (`fused_optimizer: true`).**
- Old: default (foreach) AdamW. New: `torch.optim.AdamW(..., fused=True)`. Same update rule.
- Evidence: isolated timing, optimizer step 28 ms -> 21 ms (E2), 31 -> 19 ms (E4).
- Why: free ~1-2 % speed-up, numerically the same algorithm.

**C4. Audio teacher (E4) batch size 32 -> 64.**
- Evidence: `runs/benchmark/E4_audio_teacher_bs32/` vs `runs/benchmark/E4_audio_teacher/`: per-clip cost 14 ms (bs 32, GPU util 25-35 %)
  vs ~4-6 ms (bs 64, util 46-89 %); 3.8 GB at bs 64. The audio DC-TCN is launch-bound, so bigger batches amortise kernel launches.
- Why: ~2.5x faster teacher training. The teacher is not part of the visual ablation, so this does not affect E1/E2/E3/E5 fairness.
  lr kept at 3e-4 (not rescaled) to stay close to Ma et al.'s audio setting; revisit if the teacher underfits.

**C5. CV folds validate only at the end (`val_every = epochs` in `src/cv.py`).**
- Why: CV scores the last-epoch model on the held-out fold; per-epoch held-out evaluation would only cost time
  (~1.6 min/epoch for a 3.4k-clip fold) and tempt epoch selection on the test fold.

**C6. Sweep: the SGD run uses lr 1e-2 (others keep lr 3e-4).**
- Why: AdamW's step size is not meaningful for SGD; SGD+momentum at 3e-4 would just look "broken". Deviation from a pure
  one-factor-at-a-time design, documented in `configs/sweep.yaml`.

### 2026-12-19 - Pilot study setup (20 % train subset, official split, val only)

**C7. New `--subset FRAC` / `--subset_seed` (train rows only, stratified per word); old count-based `--subset N` renamed `--smoke_n`.**
- Why: the pilot needs a cheap but representative train set. Equal clips per word (k = round(0.2 x 14,949 / 100) = 30) so no word
  is under-represented; val (1,873) and test stay whole/untouched. Seeded (subset_seed 0) so every pilot run sees the same 3,000 clips.
  Ids saved to `runs/pilot/<id>/subset_ids.csv`.

**C8. Pilot budget: Pilot A 10 epochs, Pilot B 8 epochs (instead of 30); warm-up stays 1 epoch, cosine compressed to the shorter budget.**
- Why: user-specified cheap screening. Consequence: absolute accuracies are NOT comparable with full runs, only the ranking is.

**C9. Pilot runs evaluate on val only (`--eval_sets val`); test is never scored during the pilot.**
- Why: selection on val only (user rule); keeps the test set clean for the final comparison with Daou et al.

**C10. Divergence guard: a run stops with "DIVERGED" if the epoch's train loss is not finite.**
- Why: user stop condition ("stop and ask if a run diverges").

### 2026-12-19 - Pilot moved to Colab

**C11. Pilot runs move from the laptop to Colab (T4 16 GB); `num_workers` 4 -> 2 on Colab.**
- Why: the laptop crashed twice under sustained GPU load (second time during Pilot A, E1 epoch 3/10) and the user wants it free.
  The partial laptop run is kept apart in `runs/pilot_laptop_aborted_crash/` and is NOT used. All pilot runs are on the same hardware.
- Colab gives 2 vCPUs, so 2 loader workers (training is GPU-bound; data time was ~0 with >= 4 workers on the laptop).
- Consequence: Colab seconds/epoch are not comparable with the laptop Phase-0 benchmark; batch 32, AMP, RAM cache unchanged.

**C12. Finished pilot runs keep `best.pt` only (`delete_last_when_done=true`).**
- Why: runs live on Google Drive (survive disconnects); `last.pt` (~400 MB incl. optimizer state) is still written every epoch for
  resuming and is deleted only once the run has finished.

**C13. Pilot B design (one change at a time, 8 epochs, same subset/seed), base = better of E2/E3 on val in Pilot A.**
- An extra **8-epoch base run** is added: the Pilot A runs had 10 epochs (a different cosine schedule), so B variants are compared
  against an 8-epoch reference, not against Pilot A.
- Variants: lr x0.5 (1.5e-4) and x2 (6e-4); dropout +0.1 (0.2 -> 0.3); weight decay x2 (0.01 -> 0.02); boundary on/off.
- Boundary OFF (if base = E3): same lrw_boundary model, boundary channel fed **zeros** (`zero_boundary`) - the checkpoint needs the
  513-channel input, so the channel cannot be removed; zeros remove the information only.
- Boundary ON (if base = E2): lrw_video weights + a **zero-initialised** boundary input column in the DC-TCN's input 1x1 conv (the only
  tensor that differs, 512 -> 513 inputs). Verified: at initialisation it computes exactly E2's output (max |diff| = 0.0).

**C14. Class list read from the cache (`sorted_labels.txt` copied there).** No effect on training; lets Colab run without the raw dataset.

### 2026-12-19 - Pilot A/B results (Colab T4; from `reports/pilot/pilot_summary.md`, generated by `src/pilot_report.py`)

Setup for all runs: official split, stratified 20 % train subset (3,000 clips, 30 per word, subset_seed 0), full val
(1,873 clips), seed 1, batch 32, AMP, mixup 0.4, warm-up 1 epoch + cosine. Test split not evaluated. One seed per
setting, so there is no noise estimate yet (that is why Pilot D adds a seed repeat). Short budgets on 20 % of the data:
use these numbers for ranking only.

**Pilot A (10 epochs):**

| run | init | boundary | best val top-1 (ep) | val top-5 | still rising | s/epoch |
|---|---|---|---|---|---|---|
| E3 | lrw_boundary | yes | **86.12** (10) | 98.29 | yes | 48 |
| E2 | lrw_video | no | 79.07 (10) | 94.82 | yes | 47 |
| E1 | random | no | 4.38 (10) | 16.87 | yes | 46 |

Val top-1 by epoch: E3 36.4 → 64.7 → 75.3 → 78.4 → 82.7 → 84.4 → 85.5 → 85.9 → 86.0 → 86.1;
E2 34.9 → 55.0 → 67.3 → 73.0 → 74.3 → 77.4 → 78.3 → 78.5 → 79.0 → 79.1; E1 1.3 → … → 4.4.

**Pilot B (on E3, 8 epochs, one change at a time; base = E3 with base.yaml settings):**

| variant | change | best val top-1 (ep) | Δ vs base | val top-5 | still rising |
|---|---|---|---|---|---|
| lr2 | lr 3e-4 → 6e-4 | **86.76** (8) | +1.76 | 98.24 | yes |
| base | — | 85.00 (8) | — | 98.08 | yes |
| wd2 | weight decay 0.01 → 0.02 | 84.89 (8) | −0.11 | 98.08 | yes |
| dropout+0.1 | dropout 0.2 → 0.3 | 83.72 (8) | −1.28 | 97.76 | yes |
| boundary_off | boundary channel fed zeros | 80.19 (7) | −4.81 | 95.52 | yes (final 79.93) |
| lr0.5 | lr 3e-4 → 1.5e-4 | 78.70 (8) | −6.30 | 96.85 | yes |

T4 timing: 46–50 s per epoch at 20 % (93 steps + full val), num_workers 2, channels_last on, cudnn.benchmark on.

What this tells us and the decisions taken from it:
- **Init:** English LRW initialisation is essential at this data size: E1 (random) learns almost nothing in 10 epochs
  (4.4 %), against 79–86 % for the pretrained models. E1 stays in the plan as the "no transfer" baseline but needs no
  tuning budget.
- **Boundary:** E3 beats E2 by +7.05 pp, and feeding zeros into E3's boundary channel costs −4.81 pp, so the model really
  uses the boundary input (not only the better checkpoint). Boundary stays on for the main recipe.
- **Learning rate:** the clearest knob: lr ×0.5 −6.3 pp, lr ×2 +1.8 pp, the curve still rising. → the Pilot D reference
  uses **lr 6e-4**, and D2 tests 1.2e-3 to see whether the optimum is higher still.
- **Weight decay ×2:** no visible effect (−0.11 pp, below any plausible noise) → keep 0.01.
- **Dropout 0.3:** −1.28 pp at 8 epochs (more regularisation slows a short run; may differ at 30 epochs) → keep 0.2.
- **Every curve was still rising** at the last epoch: none of the budgets is converged, so the full runs keep the
  longer 30-epoch budget. E3 with 10 epochs (Pilot A, 86.12) beat E3 with 8 epochs (Pilot B base, 85.00) at the
  same settings, which matches this.
- No run diverged; no instability visible in the curves (monotone apart from boundary_off's last epoch, −0.26 pp).

### 2026-12-20 - Options for Pilot D and the speed test (all default to the old behaviour)

**C15. `label_smoothing` (default 0.0).** It already existed in the CE loss. Checked: with KD on it applies to
the CE term only, and the KD term is unchanged (unit test `tests/test_options.py`).
Why: Pilot D3 tests label smoothing 0.1, a standard regulariser for 100-way word classification.

**C16. `mixup_alpha` 0 = off.** It already existed. Checked: alpha 0 returns the batch unchanged with λ = 1, so the
loss is plain CE (unit test, plus a 1-epoch smoke test). Why: Pilot D4/D5 test mixup off and at half strength
(0.4 → 0.2). Mixup slows a short run, and our data size differs from LRW, where 0.4 was tuned.

**C17. `eval_every` (default 1).** This is the old `val_every`, renamed (the old key still works). It validates every
N epochs and always on the last one. `best.pt` updates only on validation epochs: skipped epochs log NaN, which never
beats the best. Checked with a 3-epoch smoke test at eval_every 2: validation ran on epochs 2 and 3 only.
Why: the spec asked for it, and it saves validation time in long runs if needed. Pilot D uses 1.

**C18. `cudnn_benchmark` flag added. Code defaults for `channels_last` and `cudnn_benchmark` are now off, but
`configs/base.yaml` sets both to true.**
- That is exactly what every run so far used: `set_seed` always enabled cudnn.benchmark unless deterministic, and
  base.yaml had channels_last true. So no existing config changes behaviour.
- The speed test (C21) decides the full-run values, and the result is recorded here.
- Laptop pipeline smoke only (5 timed steps, not a measurement): channels_last was about 1.8× *slower* per step
  (0.55 vs 0.30 s/step on the RTX 4060). The T4 test will check this properly.

**C19. Test-time augmentation in `src/evaluate.py`: `--tta {none, flip, crops5, flip_crops5}`.** It averages softmax
probabilities over the views. crops5 = 4 corner + centre 88×88 crops of the 96×96 frame. The default is no TTA.
Evaluation only, so training is unchanged. Why: a free gain if it helps; Pilot D measures it on D1's best.pt (val).

**C20. `max_run_min` time guard (default off).** After each epoch, if mean epoch time × epochs exceeds the limit,
the run stops with "TOO SLOW". last.pt is kept, so it can resume. Pilot D uses 25 min (the spec's stop condition).

**C21. Speed test design (`src/speedtest.py`).**
- E3 config, batch 32, 20 % subset, 10 untimed warm-up steps (when cuDNN autotunes), then 100 timed steps.
- Four variants: baseline (both off), channels_last, cudnn_benchmark, and both. Each runs in its own process,
  because cudnn.benchmark is global to the process.
- Accuracy check: 2 epochs each for baseline seed 1, the fastest variant seed 1, and **baseline seed 2**. The extra
  baseline run gives a seed gap at the same budget, so "no accuracy loss" can be judged against noise.
- The notebook stops if the fastest variant's gap exceeds the seed gap, or if GPU util is below 60 %.

**C22. Pilot D design.**
- E3 (boundary on), 50 % stratified subset (subset_seed 0), full val, 10 epochs, eval every epoch.
- D1 reference: lr 6e-4 (the Pilot B winner), dropout 0.2, wd 0.01.
- D2 lr 1.2e-3; D3 label smoothing 0.1; D4 mixup off; D5 mixup 0.2; D6 = D1 with seed 2 (noise estimate).
- Why: 50 % (about 75 clips per word) is closer to the full data than 20 %, and Pilot A/B had no seed repeat. Flags
  for Pilot D come from the speed test: the fastest variant, unless it fails the accuracy check.

**C23. Colab runner `scripts/colab_setup.sh` + `requirements-colab.txt`.**
- Copies the cache (and processed/ if it is on Drive) to the runtime disk, clones the third-party model code,
  installs requirements and prints nvidia-smi.
- Training reads local files; runs (with last.pt / best.pt) and reports go to Drive.
- No effect on training.

### 2026-12-20 - Pilot C (laptop) and timestamp-free evaluation

**C24. Bug fix: `--set lr=6e-4` was read as the string "6e-4", and the run crashed in AdamW with a TypeError
before any training.** YAML 1.1 only reads exponent numbers as floats when they contain a dot (`6.0e-4`).
- Fix: `parse_set` now converts number-like strings explicitly (`6e-4` → 0.0006, `1.2e-3` → 0.0012).
- Earlier runs were not affected: Pilot B computed its values in Python (`0.0006`), and the config files use `3.0e-4`.
- Pilot D's script passes `lr=6e-4` / `lr=1.2e-3`, so it needs this fix. It must be pushed before Pilot D runs on Colab.

**C25. Pilot C design (laptop RTX 4060, `scripts/pilot_C.sh`).**
- Common settings: E3 (LRW boundary init + boundary input), lr 6e-4 (the Pilot B winner), 8 epochs, 20 %
  stratified subset (subset_seed 0), full val, batch 32, AMP, num_workers 4, RAM cache. channels_last and
  cudnn.benchmark stay on, as in Pilot B.
- Run C1: dropout 0.1, seed 1. Why: Pilot B showed dropout 0.3 hurting (−1.3 pp), so check the other direction.
- Run C2: dropout 0.2, seed 2. Why: a seed repeat of Pilot B lr2 (86.76 %, seed 1), our first noise estimate.
- Caveat: Pilot B ran on a Colab T4 and Pilot C on the laptop, so the C2 vs B-lr2 gap also includes hardware and
  non-deterministic cuDNN differences.

**C26. Timestamp-free evaluation (evaluation only; no training change).**
- Built by `src/data/build_eval_windows.py` into a separate cache, `C:/lrwar/cache_eval` (val only). The training
  cache is untouched.
- Evaluated by `src/eval_windows.py`, using each run's best.pt.
- Window modes:
  - word_centred: the training input; checked to be bit-identical to the cache.
  - fixed_centre: 29 frames centred on the clip centre n_src/fps/2. It is fed to the model exactly like training
    (29 × 88 × 88), so no change to how the model is fed.
  - full_clip_centre: all 29–32 frames at 25 fps (939 val clips have 30 frames, 911 have 31). Batched by length;
    the DC-TCN averages over time, so this needs no model change.
- Boundary modes:
  - true: from the CSV times.
  - zero: all zeros.
  - fixed: one span for all clips, the mean over the 14,949 train clips, 0.329–0.777 s.
- Val facts: the word centre is on average 0.055 s (sd 0.050) before the clip centre; only 24 / 1,873 clips are off
  by more than 0.2 s. The fixed-centre window holds 99.4 % of each word's frames. The fixed span agrees with the
  true boundary on 86–87 % of frames.

**Pilot C results (2026-12-20, laptop RTX 4060; `reports/pilot/pilot_C.md`).** Same recipe as Pilot B lr2: E3, lr 6e-4,
8 epochs, 20 % subset, val only. Laptop speed: 68–71 s/epoch; the T4 did 49 s/epoch.

| run | best val top-1 (ep) | val top-5 | vs Pilot B lr2 (86.76, seed 1, T4) |
|---|---|---|---|
| C1 dropout 0.1, seed 1 | 86.97 (8) | 98.08 | +0.21 pp |
| C2 dropout 0.2, seed 2 | 86.17 (8) | 97.81 | −0.59 pp (= rerun noise) |

- **First noise estimate:** a rerun of the same recipe moves best val by 0.59 pp. That includes hardware
  differences. For scale, the binomial SE of a difference at n = 1,873 is about 1.1 pp.
- **Decision: dropout stays 0.2.** 0.1 is +0.21 pp, inside the noise, so there is no reason to move away from the
  released value.
- **Pilot B gaps reread:** wd ×2 (−0.11) is noise; dropout 0.3 (−1.28) is borderline; lr ×2 (+1.76) is likely real.
- Every curve was still rising at epoch 8.

**Timestamp-free evaluation results (val; `runs/pilot/timestamp_free/results.csv`).** Drop from the normal input
(word-centred window, true boundary) to the best fully timestamp-free setting:
- E2: −2.9 pp (79.07 → 76.13, full clip).
- E3 trained with zero boundary: −3.0 pp (80.19 → 77.20, full clip).
- E3 boundary models: −7.8 to −10.6 pp (best recipe, Pilot B lr2: 86.76 → 77.84, full clip + fixed mean span).
- The E3 dependence comes from the boundary vector, not the window. True boundary with the clip-centre window costs
  only 1.5–2.9 pp; the fixed span instead of the true one costs 8.8–12.1 pp.
- **All-zero boundaries collapse the boundary models to 5–12 %.** They never saw zeros in training, so never use
  zeros with them.
- The full clip is never worse than the fixed clip-centre window.
- Without timestamps every model scores 74–79 %, within about 1–2 seed gaps of each other: the seed-2 rerun alone
  moved E3's timestamp-free score by 2.3 pp.
- Consequence for the app: proposed "boundary augmentation" pilot, waiting for user approval and not run. It would
  replace the true boundary with the fixed or a jittered span on a share of training clips.

**C27. Boundary augmentation (`boundary_aug`, default null = off), approved by the user 2026-12-20; Pilot C3.**
- What it does: on a training clip, with probability p = 0.5, the boundary vector is rebuilt from an approximate
  word span:
  - half the time (p_fixed 0.5), the fixed mean train span 0.329–0.777 s, i.e. exactly the app's no-timestamp input;
  - otherwise the true span with start and end each shifted by U(−0.1, +0.1) s (±2.5 frames).
  - Same frame-centre rule as the cache. Mixup still mixes the (augmented) boundaries.
  - Eval and val datasets never augment (unit test).
- Why: timestamp-free evaluation showed the boundary models lose 8–12 pp when given the fixed span, and collapse when
  given zeros. They have only ever seen exact boundaries. Training on approximate boundaries may keep the gain from
  the true boundary while making the timestamp-free input usable, giving one model for the benchmark and the app.
- Run C3: dropout 0.2, seed 1, and otherwise exactly the Pilot B lr2 / C2 recipe (E3, lr 6e-4, 8 epochs, 20 % subset,
  val only, laptop).
- Judged by two numbers: val with true boundaries (vs 86.76 / 86.17) and val timestamp-free (full clip + fixed
  span, vs 77.84 / 75.55).

**Pilot C3 result (boundary augmentation, C27; laptop, seed 1).**
- With true timestamps: best val 85.48 at epoch 8, still rising (−1.28 pp vs Pilot B lr2's 86.76; C2 was 86.17).
- Timestamp-free:
  - full clip + fixed span 79.34 (+1.50 vs B lr2, +3.79 vs C2);
  - word-centred window + fixed span 81.95 (+5.39 vs B lr2);
  - zero boundary 26.6 % (B lr2: 9.4 %).
- Read: robust to an approximate boundary, but the window-placement gap remains, and the timestamp-free gain is
  within the 2.3 pp seed spread on that metric.
- **Decision:** do not adopt for the benchmark recipe (costs about 1 pp). Keep it as the app-model candidate.
  Temporal-shift augmentation is proposed next (needs approval, not run).

**C28. Temporal-shift augmentation (`aug.time_shift_max`, default 0 = off), approved by the user 2026-12-20 with a
limit; Pilot C4.**
- What it does: on each training clip the 29 cached frames are shifted by s ~ U{−3..+3} frames, with the edge frames
  repeated; this is the simple version, with no wider cache. The boundary vector moves with the frames, so the word
  is no longer always at frame 14. Train only; validation unchanged.
- Why: after boundary augmentation (C3), the remaining timestamp-free loss is window placement (C3 −2.6 to −4.9 pp
  when the window is not word-centred). In val, the word centre sits 0.055 s (sd 0.050) before the clip centre, and
  the full clip adds 1–3 frames, so ±3 frames covers that offset.
- Run C4: the C3 recipe (boundary_aug p 0.5) + time_shift_max 3, seeds 1 and 2.
- **Stop rule set by the user:** adopt only if it clearly helps, i.e. more than about 3 pp over C3 (79.34) on the
  no-timestamp measure (full clip + fixed span). Otherwise stop here and move on.

**Pilot C4 result (time shift, C28; laptop, about 8.3 min per run).**
- Seed 1: best val 86.01 (ep 8). Seed 2: best val 85.37 (ep 7).
- No timestamps (full clip + fixed span): 81.21 / 80.78, mean 81.00, which is **+1.66 pp over C3** (79.34).
- **Decision: below the user's ~3 pp bar, so not adopted; the timestamp-free line stops here.**
- Noted, without changing the decision:
  - it closes the window-placement gap (clip-centre window 81.26 mean, +4.2 vs C3);
  - it costs nothing with timestamps (85.69 mean);
  - it is the best app candidate measured (about 81 % without timestamps).

### 2026-12-20 - Pilot D results (Colab T4; TTA and report on the laptop)

Setup: E3, official split, 50 % stratified train subset (7500 clips, subset_seed 0), full val (1873 clips), 10 epochs,
eval every epoch, batch 32, base recipe lr 6e-4 / dropout 0.2 / wd 0.01 / mixup 0.4, channels_last + cudnn_benchmark on.
Report: `reports/pilot/pilot_D.md` (+ `pilot_D_runs.csv`, `pilot_D_epochs.csv`, `pilot_D_tta.csv`). Val only.

**Speed test (Step 2, 100 timed steps, T4).**
- s/step: baseline 0.435, channels_last 0.328, cudnn_benchmark 0.369, both 0.317 (×1.37). GPU util 86–90 %.
- Accuracy at 2 epochs: both 60.44 vs baseline 60.60 (seed 1); baseline seed 2 was 56.75, so the flag gap
  (0.16 pp) is far inside seed noise (3.85 pp).
- **Decision: keep both flags on (already the base.yaml value, the old behaviour); no config change.** T4/Colab only.
  On the laptop, channels_last was slower in a 5-step smoke test, which is not a measurement.

**Recipe runs (Step 3), best val top-1 (epoch), Δ vs D1:**
| run | change | best val | Δ vs D1 | macro-F1 |
|---|---|---|---|---|
| D1 | reference | 92.95 (9) | — | 92.88 |
| D2 | lr 1.2e-3 | 92.74 (9) | −0.21 | 92.70 |
| D3 | label smoothing 0.1 | **93.49 (9)** | **+0.53** | **93.41** |
| D4 | mixup off | 92.58 (8) | −0.37 | 92.49 |
| D5 | mixup 0.2 | 92.69 (9) | −0.27 | 92.63 |
| D6 | D1, seed 2 | stopped at epoch 3 (85.26) | not used | — |

- D6 stopped when the Colab runtime quota ran out. Drive kept only epochs 1–3 of its log, and last.pt from epoch 2
  (later epochs never synced). **Decision (user, 2026-12-20): do not finish it; close Pilot D without it.** Reasons:
  it followed D1 up to epoch 3 (85.26 vs 85.42); one more seed gives only a rough noise figure; finishing it on the
  laptop would mix GPUs and need a looser time limit.
- So there is no measured seed noise at 50 %. The approximate yardstick is the Pilot C rerun gap (0.59 pp, 20 % subset).
  Every Pilot D difference is within it or at its edge; the binomial 2 SE is 1.67 pp.
- `src/pilot_d_report.py` changed so a partial D6 is never used as the noise estimate (it would have given 7.7 pp).
  The fallback yardstick is marked * in the report.

**TTA on D1 best.pt (epoch 9; run on the laptop RTX 4060, val):** none 92.95 (same as D1's own eval, sanity check
passed), flip 92.85 (−0.11), crops5 93.17 (+0.21), flip_crops5 93.27 (+0.32, 10 views). Small; optional at
reporting time, chosen on val and reported apart from the single-view number.

**Decisions for the full-run recipe (pending the user's planning call):**
- Keep lr 6e-4 (D2 slower early, no gain).
- Keep mixup 0.4 (off / 0.2 both slightly lower; 30 epochs on the full set will overfit more).
- **Add label smoothing 0.1**: best run, best macro-F1, ahead of D1 at every epoch. The gain (+0.53 pp, ~10 clips)
  is at the edge of noise, so it is adopted as a cheap, low-risk change, not a proven gain.
  `configs/base.yaml` is not changed (default stays 0.0 so the existing runs keep their meaning); the full-run
  config/overrides set it.
- Run at least two seeds of the final recipe, since Pilot D could not measure seed noise.

### 2026-12-20 - Full E3 run setup (Colab T4)

**C29. Full E3 = Pilot D3 recipe on all official train clips (`configs/E3_full.yaml`).**
- Settings: E3 (LRW video+boundary init, boundary input), official split, 14,949 train / 1,873 val, 30 epochs, batch 32,
  lr 6e-4, dropout 0.2, weight decay 0.01, mixup 0.4, label smoothing 0.1, select best on val, eval every epoch,
  channels_last + cudnn_benchmark on, num_workers 2, cache_ram off. No boundary or time-shift augmentation.
- Why: these are the Pilot D decisions above. Label smoothing is the only change from the Pilot C recipe.
- Matches the teammate's E1_full (`configs/E1_full.yaml`) on every training setting, so E1 vs E3 differs only in
  init + boundary input.
- Seeds: 1 first, then 2 (`SEED=` in `scripts/E3_full.sh` / the notebook). Two seeds because Pilot D could not
  measure seed noise.
- Val only. The test split is scored once, later, after the comparisons are fixed (user's rule).
- Runs: `runs_root/E3_lrw_boundary_official_s<seed>_full`, resumable. `src.e3_full_check --prepare` (reusing the
  E1 checks) refuses to resume if the code, cache or config changed, or if Drive synced the log and last.pt out of
  step (the failure that cost D6).
- Local checks done before the first run: config/cache/model check for seeds 1 and 2 passed (init from
  lrw_resnet18_dctcn_video_boundary.pth, 51,883,044 params); a 1-epoch smoke run on 64 clips trained and evaluated
  end to end (runs/smoke_e3full/, not a result).

**Full E3 result, seed 1 (C29; Colab T4, 0 resumes).**
- Source: `reports/results/E3_lrw_boundary_official_s1_full/E3_full.md` on Drive, generated by `src.e3_full_report`
  from the logged run `runs/E3_lrw_boundary_official_s1_full` (pasted by the user 2026-12-20). Project commit
  85ee2701 (matches the pushed E3 setup), TCN 0cc99fab. **Not yet checked against the local copy of the results zip.**
- Val (1,873 clips), best.pt = epoch 28: **top-1 96.16 %**, top-5 99.36 %, macro precision 96.31 %, macro recall
  96.13 %, macro F1 96.11 %. Final epoch (30): 96.05 %.
- New best in the last three epochs: yes (epoch 28). The cosine schedule is near its floor there, so a longer run
  would not obviously help.
- Time: 94.8 min of logged epochs (~3.2 min/epoch, close to the 3.3 min estimate), plus checkpoint writes and the final eval.
- vs the pilots: Pilot D3 (same recipe, 50 % subset, 10 epochs) reached 93.49 %; the full run adds +2.67 pp.
- Not comparable yet to Daou et al. (85.85 %): theirs is **test** top-1, this is val. The test split stays untouched
  until the comparisons are fixed.
- Next: seed 2 (`SEED=2`), for a seed-noise figure on the full recipe.

### 2026-12-21 - Full-run setup for E2, E3 + C4 augmentation, E4 and E5 (Colab T4)

All four: official split, all 14,949 train clips, 1,873 val, 30 epochs, best on val, eval every epoch, val only (test
held out), num_workers 2, cache_ram off. Shared files: `scripts/full_run.sh <EXP>` (SEED env),
`src/full_check.py --exp <EXP>`, `src/full_report.py`, notebooks `colab/<EXP>_full_colab.ipynb`. The existing E1/E3
files are untouched, so E3 seed 2 is unaffected.

**C30. Full E2 (`configs/E2_full.yaml`).** LRW video init, no boundary input, exactly the E1_full / E3_full recipe
(lr 6e-4, dropout 0.2, wd 0.01, mixup 0.4, label smoothing 0.1, bs 32). Why: RQ1 (does LRW pretraining help) and
the E2-vs-E3 boundary comparison need identical training settings. Seeds 1 and 2.

**C31. Full E3 + C4 augmentation (`configs/E3_c4aug_full.yaml`, run id `..._full_c4aug`).** The E3_full recipe +
boundary_aug {p 0.5, p_fixed 0.5, jitter 0.1 s} (C27) + aug.time_shift_max 3 (C28).
- Why: the user asked for it as the full app model. Pilot C4 did not meet the 3 pp bar for the *benchmark* recipe,
  but it was the best measured timestamp-free model (~81 % vs 75.6–77.8 for plain E3, 20 % subset). E3_full stays
  the benchmark model; this run is judged on the timestamp-free evaluation, run on the laptop afterwards
  (`src.eval_windows`, local eval cache).
- The boundary-aug span (mean official-TRAIN word start/end, 0.32869–0.77690 s) is written out in the config.
  Why: `src.train` adds the span to the saved config when it is missing, so the saved config would never match the
  config file and every resume would be refused. The value is exactly what `src.train` computes (checked: same
  training loss in the smoke run), and `src.full_check` recomputes it from the train rows and stops on any difference.

**C32. Full E4 audio teacher (`configs/E4_full.yaml`, via `src.teacher`).** Recipe unchanged from configs/E4.yaml:
LRW audio+boundary init, bs 64 (C4), lr 3e-4, mixup 0.4, babble noise, **no label smoothing**.
- Why no change: the pilots tuned only the visual model. Smoothing the teacher would flatten the soft targets it exists
  to provide.
- Writes `runs/E4_audio_teacher_official_s1_full/teacher_logits.npy` (logits of all train clips, NaN elsewhere).
- Single teacher, not cross-fitted (the E5.yaml plan). Caveat: the teacher predicts clips it trained on, so its
  targets are more confident than on unseen clips; T 4 softens them. `src.teacher --crossfit` is the alternative if E5
  shows no gain.
- Needs `cache/audio.npy` on Drive.

**C33. Full E5 (`configs/E5_full.yaml`).** The E3_full recipe + KD from the full E4 teacher (seed 1 for every student
seed): alpha 0.5, T 4, label smoothing on the CE term only. Why: RQ3, with E3_full as the no-KD reference, identical
otherwise.
- `src.full_check` stops unless the teacher file has targets for exactly the official train rows (none on val/test),
  is a non-cross-fit full E4 run, and (on resume) still has the sha256 recorded when the run started.
- The resume check accounts for the two keys `src.train` adds to the saved distill config (resolved path, dummy flag).

**Local checks (laptop, scratch runs_root, not results):**
- `full_check` passed for E2, E3_c4aug and E4 (E4: audio.npy int16 (18683, 18560), 44,548,836 params).
  E5 stops correctly without a teacher.
- E4 teacher smoke (64 clips) wrote teacher logits.
- E5 refused a 64-row teacher, a teacher with one val row, and a teacher changed after the run started; it accepted
  a full train-row file.
- Runs interrupted after epoch 3:
  - E5 and E3_c4aug passed the resume check.
  - An E2 run killed while writing its checkpoint (best.pt at epoch 3, last.pt.tmp half written) was refused as
    designed (same check as E1).
- Reports built for E2, E3_c4aug, E4 and E5 smoke runs; 26 unit tests pass.

**Full E4 result, seed 1 (C32; Colab T4, 0 resumes).**
- Source: `runs/E4_audio_teacher_official_s1_full/` (downloaded from Drive and moved out of its download wrapper
  folder). Report rebuilt locally: `reports/results/E4_audio_teacher_official_s1_full/E4_full.md`. Project commit
  3e79e38 (the pushed full-run setup), TCN 0cc99fab.
- Val (1,873 clips), best.pt = epoch 15: **top-1 99.63 %** (7 errors), top-5 99.95 %, macro F1 99.62 %.
  Final epoch (30): 99.41 %.
- Curve: 95.78 % after epoch 1, ≥ 99.0 % from epoch 6, then flat at 99.04–99.63 %. The best epoch is ahead of the
  plateau by about 4 clips, so best-on-val picked a lucky epoch more than a better model.
- Train top-1 (on mixup inputs, as logged) ~80 %.
- Time: 40.0 min of logged epochs (~80 s/epoch).
- Remaining confusions are mostly article / no-article pairs (الرئيس / رئيس, المجلس / مجلس).
- Teacher file `teacher_logits.npy`: targets for exactly the 14,949 train rows, none on val/test (checked locally
  with `src.full_check`), sha256 e579684f5123….
  - Top-1 on its own training clips 99.91 % (vs 99.63 % on val): the over-confidence concern in C32 is small,
    because the teacher is nearly as accurate on unseen clips. Cross-fitting would change little; not needed.
  - Softness of the targets (computed from the file): mean top probability 0.996 at T 1, 0.163 at T 4. At T 4 the
    true class averages 0.163 and the rest is spread over the other 99 words, so the KD term mostly carries how the
    teacher ranks the wrong words.
- vs the visual models: E3_full seed 1 is 96.16 % val. Audio is the easier modality here, as expected for a teacher.
- Next: E5 (`colab/E5_full_colab.ipynb`) can run now; it reads this teacher from Drive.

**Full E3 + C4 augmentation result, seed 1 (C31; Colab T4, 0 resumes).**
- Source: `runs/E3_lrw_boundary_official_s1_full_c4aug/` (downloaded from Drive into `runs/pilot/`, moved to
  `runs/`). Report rebuilt locally: `reports/results/E3_lrw_boundary_official_s1_full_c4aug/E3_c4aug_full.md`.
  Project commit 3e79e38, TCN 0cc99fab. Saved config has the written-out span and time_shift_max 3 as intended.
- **With true boundaries** (val, 1,873 clips; best.pt = epoch 26): top-1 **95.57 %**, top-5 99.36 %, macro F1 95.43 %.
  Final epoch 95.36 %.
  - −0.59 pp vs plain E3_full (96.16 %), the same small cost the pilot showed (C4 85.69 vs ~86.2–86.8).
  - Curve: 78.48 % after epoch 1 (plain E3 pilots start higher: the augmented boundaries make early epochs harder);
    ≥ 95 % from epoch 18; flat at 94.5–95.6 % after that.
- Time: 91.4 min of logged epochs (~3.0 min/epoch).
- **Timestamp-free evaluation** (laptop, `src.eval_windows --merge`, val only, best.pt epoch 26;
  `runs/pilot/timestamp_free/results.csv`):

| window | true boundary | fixed span (no timestamps) | zero boundary |
|---|---|---|---|
| word-centred | 95.57 (= the run's own val score: sanity check passed) | 94.23 | 81.74 |
| fixed centre | 94.71 | 93.65 | 77.90 |
| full clip centre | 95.09 | **93.97** | 78.27 |

  - **No timestamps at all (full clip + fixed span): 93.97 %**, only −1.60 pp below the true-boundary score. At the
    20 % pilot scale C4 lost ~4.8 pp (86.01 → 81.21) and plain E3 lost 8–10 pp.
  - All three windows land within 0.6 pp with the fixed span, so window placement no longer matters.
  - Even with an all-zero boundary it keeps 78–82 % (pilot boundary models: 5–18 %).
  - **Missing comparison:** plain E3_full on the same evaluation. Its best.pt is on Drive only, so the no-timestamp
    cost of the *full* plain model has not been measured yet; the 8–10 pp figure is from the 20 % pilots.
- Read: for the app (no timestamps) this is the model to use: 93.97 % without timestamps for 0.59 pp less with
  them. E3_full stays the benchmark model (the best true-boundary score).

**Timestamp-free evaluation of plain E3_full, seed 1 (laptop, 2026-12-21; val only).**
- Source: `runs/E3_lrw_boundary_official_s1_full/` (downloaded from Drive into `runs/pilot/`, moved to `runs/`;
  project commit 85ee2701). `src.eval_windows --merge` on best.pt (epoch 28) → `runs/pilot/timestamp_free/results.csv`,
  console log `eval_console_full_e3.log`.
- This also checks the pasted Colab report: summary.json has val top-1 0.96156 at epoch 28, as logged above.

| condition (val top-1) | plain E3_full | E3 + C4 aug full | C4 − plain |
|---|---|---|---|
| true boundary, word-centred window | 96.16 (= its own val: sanity check passed) | 95.57 | −0.59 |
| average span, word-centred window | 86.76 | 94.23 | +7.47 |
| **full clip + average span (no timestamps)** | **88.20** | **93.97** | **+5.77** |
| full clip + true boundary | 96.00 | 95.09 | −0.91 |
| fixed centre + average span | 88.09 | 93.65 | +5.56 |
| all-zero boundary (best window) | 31.23 | 81.74 | |

- Plain E3 loses 7.96 pp without timestamps (96.16 → 88.20); C4 loses 1.60 pp (95.57 → 93.97).
- Pilot comparison (20 % subset, 8 epochs): plain E3 77.84 and C4 ~81.0 without timestamps (gap ~3.2 pp). On full
  data both are much higher and **the C4 advantage is larger (+5.77 pp)**. The pilot direction holds; the pilot
  under-stated the size.
- Seed caveat: one seed each. The two true-boundary scores differ by 0.59 pp, on the order of the pilot rerun gap; the
  no-timestamp gap (5.77 pp) is about ten times that.
- Decision stands: E3 + C4 for the app, plain E3_full for the benchmark. E2 (no boundary input; window comparison
  only) is added when it finishes.

**Full E2 result, seed 1 (C30; Colab T4, 0 resumes).**
- Source: the results zip `runs/E2_lrw_video_official_s1_full/E2_lrw_video_official_s1_full_results.zip` (config,
  summary, train_log, val outputs; checked against the report in the same folder). That folder holds the report
  output only; **best.pt is not local yet**. Project commit 3e79e38, TCN 0cc99fab.
- Settings as planned: LRW video init, no boundary input, lr 6e-4, label smoothing 0.1, mixup 0.4, 14,949 train clips.
- Val (1,873 clips), best.pt = epoch 29: **top-1 94.18 %**, top-5 99.20 %, macro F1 94.02 %. Final epoch 94.02 %.
- Curve: 72.82 % after epoch 1, still creeping up at the end (93.65 → 94.18 over epochs 25–29).
- Time: 89.2 min of logged epochs.
- Top confusions: article / no-article pairs again (القوات/قوات, المجلس/مجلس, الرئيس/رئيس).
- **vs E3_full (same recipe + boundary input): 94.18 vs 96.16 = −1.98 pp**, so the true boundary input is worth about
  2 pp on full data. Pilot A (20 %) had E2 79.07 vs E3 86.12 (−7.05): the boundary gain shrinks a lot with more data.
- E2 has no boundary input, but its 94.18 % still uses timestamps: the val window is centred on the word.
  Its no-timestamp score is the full-clip window (`src.eval_windows`), which waits for its best.pt. Pilot A's E2 lost
  2.94 pp that way (79.07 → 76.13). Until it is measured, E2 vs E3 + C4 without timestamps (93.97 %) is open.

### 2026-12-21 - Timestamp-free evaluation of the full E1, E_Baseline and E2 runs (laptop, val only)

- Files: the user copied `best.pt` + `config.json` for three runs into the project root (`*_con_best` folders).
  Moved by run id to `runs/E1_random_official_s1_full/`, `runs/E_Baseline_official_s1_full/` (the teammate's Daou et
  al. VO reproduction) and `runs/E2_lrw_video_official_s1_full/` (next to its report and results zip). Nothing was
  overwritten. Only checkpoints and configs are local for E1 and E_Baseline (no train_log / summary), so their
  training curves are not logged here.
- **Code change (`src/eval_windows.py`):** a model with `architecture: daou_vo_mstcn` is built with
  `src.e_baseline.build_model` (the teammate's own builder; same 29×88×88 centre-crop input, mean pooling over any T).
  Why: the shared `build_model` only knows the ResNet + DC-TCN models. Other runs are unchanged. `eval_windows.py` is
  not in the resume fingerprint, so no run is affected.
- Run: `src.eval_windows --merge` (console `runs/pilot/timestamp_free/eval_console_full_e1_base_e2.log`).
  Sanity: each word-centred score equals the val score stored in its best.pt.

**All full runs, seed 1, val top-1 (%):**

| model | epoch | word-centred window (uses timestamps) | fixed centre | **full clip (no timestamps)** |
|---|---|---|---|---|
| E_Baseline (Daou VO reproduction, 30 ep) | 27 | 85.26 | 83.29 | 83.40 |
| E1 (random init) | 30 | 88.57 | 84.09 | 87.29 |
| E2 (LRW video init) | 29 | 94.18 | 91.46 | 92.10 |
| E3 (+ true boundary input) | 28 | 96.16 (true boundary) | 88.09 (avg span) | 88.20 (avg span) |
| E3 + C4 aug | 26 | 95.57 (true boundary) | 93.65 (avg span) | **93.97 (avg span)** |

- With timestamps, the ranking is E3 > E3 + C4 > E2 > E1 > E_Baseline.
  - LRW init (E1 → E2) +5.61 pp; boundary input (E2 → E3) +1.98 pp.
  - E1 is +3.31 pp over the baseline reproduction.
- **Without timestamps, E3 + C4 is best (93.97 %), +1.87 pp over E2 (92.10 %)**, and E2 beats plain E3 (88.20 %).
  - Plain E3 depends on the true boundary; without it, it falls below the model that never had one.
  - E2 loses 2.08 pp on the full clip (pilot A: −2.94).
- One seed per model. The pilot rerun gap (0.59 pp) is the only noise yardstick, so E3 + C4 vs E2 without timestamps
  (1.87 pp) is likely real but not settled; E3 seed 2 will give the first full-data noise figure.
- E_Baseline's 85.26 % is val; Daou et al.'s 85.85 % is test (and 2000 epochs in the paper). Not comparable until
  the test split is scored.

**Full E5 result, seed 1 (C33; Colab T4, 0 resumes).**
- Source: `runs/E5_lrw_boundary_kd_official_s1_full/` (complete run folder). Report rebuilt locally:
  `reports/results/E5_lrw_boundary_kd_official_s1_full/E5_full.md`. Project commit 281d9c15; training-code
  fingerprint identical to E2/E3/E4 full (561a8708…).
- Teacher: `teacher_revision.json` sha256 e579684f5123… = the E4 file verified locally (C32), best epoch 15. Saved
  config: alpha 0.5, T 4, label smoothing 0.1 (CE term only), mixup 0.4, lr 6e-4, as planned.
- Val (1,873 clips), best.pt = epoch 26: **top-1 96.58 %**, top-5 99.36 %, macro F1 96.51 %. Final epoch 95.94 %.
  Time: 88.0 min of logged epochs.
- **vs E3_full (identical except KD): +0.42 pp (96.58 vs 96.16)**.
  - Paired on the same val clips: 24 clips only E5 gets right, 16 only E3 gets right, 48 both miss. Exact McNemar
    p = 0.27, so **not significant** with one seed each.
  - The gap is also below the 0.59 pp rerun yardstick.
  - Curves: E5 ahead at most epochs from 16 on (e.g. 95.52 vs 94.77 at epoch 16), but the final epochs are close
    (30: 95.94 vs 96.05).
  - Read: KD possibly helps a little; not shown yet. E3 seed 2 (and an E5 seed 2) would settle it.
- Top confusion: على/عن (7), then article pairs (الرئيس/رئيس).
- **Timestamp-free** (`src.eval_windows --merge`; word-centred + true = 96.58, sanity check passed):
  - full clip + average span **87.56 %**, fixed centre + average span 87.56 %, word-centred + average span 86.55 %;
  - all-zero boundary 11.7–13.0 %.
  - Same dependence on the true boundary as plain E3 (88.20 % / 31 %), slightly worse; KD does not make the model
    usable without timestamps. E3 + C4 (93.97 %) stays the app model.
- Current best with timestamps: E5 96.58 > E3 96.16 > E3 + C4 95.57 > E2 94.18 > E1 88.57 > E_Baseline 85.26 (val, one
  seed each; E5 vs E3 not significant).

### 2026-12-21 - Final-evaluation, CV and report tooling (built and smoke-tested only; no training, test not touched)

**C34. `src/eval_test.py` (+ wrapper `scripts/eval_test.py`): final evaluation of best.pt, once per model.**
- Conditions, named the same for every model:
  - `with_timestamps`: word-centred window, + true boundary for boundary models;
  - `avg_span`: same window + the mean train span (boundary models only);
  - `no_timestamps`: full clip, + average span for boundary models.
- Writes per run/condition `eval_<part>_best_<condition>/` (metrics incl. date + best.pt sha256, classification
  report, confusion matrix csv/png, per-word accuracy, confused pairs, predictions), plus
  `reports/results/final_eval/summary_<part>.csv/.md`.
- Safety:
  - `--split` is required, and `--dry_run` is refused unless `--split val`.
  - Existing results for a run + condition stop the whole call before any model runs, unless `--force`.
  - Every test evaluation is appended to `runs_root/test_eval_ledger.csv` (date, run, condition, sha256, epoch, top-1,
    forced). The checkpoint is always the run's own best-on-val best.pt; nothing is selected on test.
- `--compare A B`: paired exact McNemar + paired bootstrap 95 % CI (10,000 resamples, seed 0) for each top-1 and
  the difference, per common condition, from the saved predictions (no model run). It stops if the two runs were
  scored on different clips.
- Why: the final test numbers must come from one recorded pass with the conditions fixed in advance.
- Supporting changes (old behaviour unchanged):
  - `src/data/build_eval_windows.py` gains `--split official|speaker --part val|test`. The default (official val)
    still writes the original files (rebuilt into a scratch folder: all 10 arrays byte-identical to the existing
    cache). Other parts go to `cache_eval/<split>_<part>/`, with the average span from THAT split's train part.
  - `src/eval_windows.py` gains `load_windows(paths, split, part)` and a shared `build_eval_model`.
- Smoke (`--split val --dry_run`, laptop, the 6 official full runs): every number equals the logged val evaluation
  (e.g. E3 + C4 95.57 / 94.23 / 93.97). Rerun refused, test dry run refused, no ledger written. Speaker-val windows
  built (1,818 clips, span 0.3251–0.7800 s); test windows not built.
- **First val significance results (dry run; val was also used for best-epoch selection, so slightly optimistic):**
  - E3 + C4 vs E2, no timestamps: +1.87 pp, 95 % CI [+0.75, +2.94], 71 vs 36 discordant clips, McNemar p = 0.0009.
  - With timestamps: +1.39 pp [+0.59, +2.19], p = 0.0013.
  - E5 vs E3, with timestamps: +0.43 pp [−0.21, +1.07], p = 0.27 (not significant, as above).

**C35. `src/cv.py` extended (+ `scripts/cv_c4aug.sh`, `colab/CV_c4aug_colab.ipynb`): 5-fold CV of the C4 recipe.**
- Stratified 5 folds over official train+val (16,822 clips), `configs/E3_c4aug_full.yaml`, 12 epochs/fold (cv.yaml),
  seed 1. Each fold's last-epoch model is scored on the held-out fold (as before; best-epoch selection on the
  held-out fold would bias it). Test untouched.
- New options:
  - `--fold_ids 0,1` runs a subset of folds. `--folds` already meant K, so its meaning was kept.
  - `--summarize` aggregates folds from several machines.
  - A time estimate is printed before training: T4 rate measured from E3_c4aug_full (0.0122 s per clip-epoch),
    laptop from Pilot C (0.0234). That gives ~36 min/fold and ~3.0 h for 5 folds on a T4, ~5.7 h on the laptop.
  - When all K folds are in: `cv_summary.csv` (per fold + mean + std) and `cv_plot.png` (per-fold bars with
    mean ± std; per-fold train/held-out curves, train marked as mixup inputs).
- The shell script passes `--val_every 1` (held-out curves); this does not affect the scored last epoch.
- Note: the C4 boundary-aug span is the official-train mean (written in the config). In CV some of those clips are
  held out; it is one mean start/end pair, so the leak is negligible, but it is noted.
- Smoke (scratch runs_root, 600-clip subset, 2 folds × 2 epochs): fold 0 and fold 1 run as separate calls, then
  `--summarize` wrote all outputs.

**C36. `src/report_assets.py` (new; `src/report_plots.py` unchanged): every report table and figure from logged files.**
- Writes `reports/results/assets/`:
  - the main model table (val, and test once `eval_test` has run; with timestamps / average span / no timestamps);
  - the ablation bar chart (Baseline, E1, E2, E3, E3 + C4, E5, E5b when present; val, and test later);
  - curves for every full and pilot run, with the mixup caption;
  - confusion matrices, top-20 confused pairs and sorted per-word accuracy;
  - the pilot hyperparameter table (15 pilot runs found);
  - the CV table, and the speaker-split table (empty until those runs exist).
- When a run has only best.pt locally, its val outputs are read from its results zip (E2).
- Ran on the current runs: 7 main models, 20 curve figures.

### 2026-12-21 - Full-run setup for E5b (C4 + KD) and E2_c28 (E2 + time shift) (Colab T4; built, not run)

Same setup as the other full runs: official split, seed 1, 30 epochs, bs 32, lr 6e-4, dropout 0.2, wd 0.01, mixup 0.4,
label smoothing 0.1, channels_last + cudnn_benchmark, best on val (best.pt = weights only), one last.pt overwritten
each epoch, val only. Run with `colab/E5b_full_colab.ipynb` / `colab/E2_c28_full_colab.ipynb` (one per account).

**C37. E5b = E3 + C4 + distillation (`configs/E5b_c4_kd_full.yaml`, run id `E5b_c4_kd_official_s1_full`).**
- Config: E5_full (KD alpha 0.5, T 4, label smoothing on the CE term only, teacher
  `E4_audio_teacher_official_s1_full`) + the C4 augmentations, exactly as in E3_c4aug_full:
  - boundary_aug p 0.5, p_fixed 0.5, jitter ±0.1 s, span written out;
  - time_shift_max 3.
- Why: E3 + C4 is the no-timestamp model and E5's KD gave +0.42 pp with timestamps (not significant). E5b tests
  whether KD adds to the C4 model, on top of its robustness without timestamps.
- **KD alignment with the time shift:** no code change is needed.
  - The teacher logits are one 100-way vector per clip, computed from the clip's audio, indexed by cache row.
  - `src.train` looks them up by the batch's row indices (`teacher[idx]`, train.py:116).
  - The time shift and boundary augmentation only change the clip's video frames and boundary vector inside the
    dataset, so the shifted clip keeps its own teacher target. Mixup mixes the teacher targets with the same
    lambda and permutation as the frames.
  - With ±3 frames the word stays in the 29-frame window (word span ~11 frames around frame 14, edges repeated),
    so the per-clip target is still the right word distribution.
- **Teacher hash check:** `src.full_check` now refuses to train E5 / E5b unless the teacher file's sha256 starts with
  e579684f5123 (the verified E4 file). Tested: a file with every logit scaled by 1.0001 was refused (bb15e896e75d…).
  The real local file passed.

**C38. E2_c28 = E2 + time shift (`configs/E2_c28_full.yaml`, run id `E2_c28_official_s1_full`).**
- Config: E2_full (LRW video init, no boundary input, no teacher) + aug.time_shift_max 3. No boundary augmentation.
- Why: E2 is the best model that needs no boundary input (92.10 % val without timestamps). The time shift closed the
  window-placement gap for the boundary model (C4); this tests whether it does the same for E2.

**Divergence guard (both runs): `src/guarded_train.py`.** It runs `src.train` unchanged, through its log hook.
- If the best val top-1 after epoch 8 is below 20 % (including epochs logged before a resume), it writes
  `DIVERGED.txt` and exits 3. The stop happens after that epoch's checkpoints and log row are written.
- `scripts/full_run.sh` then refuses to restart that run, and nothing else is started.
- Why a wrapper: `train.py`'s sha256 is part of the resume check, so it is not edited.
- Only E5b / E2_c28 use it. Tested in a scratch folder:
  - a near-chance 64-clip run stopped at epoch 8 (last.pt epoch 8, 8 log rows);
  - `full_run.sh` then exited 3;
  - a run with an earlier epoch at 25 % was not stopped.

**Other local checks (laptop, scratch runs_root, not results):**
- `full_check` passes for both. Init: E5b from lrw_resnet18_dctcn_video_boundary (51,883,044 params), E2_c28 from
  lrw_resnet18_dctcn_video (51,882,532).
- Both interrupted after epoch 4 and passed the resume check (saved config = config file).
- E5b's log shows the teacher and the written-out span in use. 26 unit tests pass.
- After the runs (laptop): report via `full_report`, then:
  - the window evaluation (`src.eval_windows --merge`);
  - McNemar on the same val clips (`src.eval_test --split val --dry_run --run_dirs <new run>`, then `--compare`)
    for E5b vs E3_c4aug and E2_c28 vs E2;
  - time per epoch, total minutes and peak memory from train_log.csv.

**Full E2_c28 result, seed 1 (C38; Colab T4, 0 resumes).**
- Source: the run's files, copied loose into `runs/` by the user; moved into `runs/E2_c28_official_s1_full/`
  (config, summary, train_log, revisions, data_indices, eval_val_best, report). **No best.pt, and eval_val_best has
  no predictions.npz**, so the window evaluation and the McNemar test against E2 wait for best.pt.
- Project commit f2960b0d; training-code fingerprint 561a8708… (same as every full run). Saved config as planned:
  LRW video init, no boundary input, no teacher, no boundary aug, time_shift_max 3, lr 6e-4, LS 0.1, mixup 0.4.
- Val (1,873 clips), best.pt = epoch 30: **top-1 94.07 %**, top-5 98.88 %, macro F1 93.88 %. Final epoch = best.
  - No divergence: 69.14 % after epoch 1, 90.18 % at epoch 8.
  - Still creeping up at the end (93.75 → 94.07 over epochs 25–30).
- Time: 87.9 min of logged epochs, mean 176 s/epoch; peak memory 12.0 GB allocated (T4 16 GB). E2: 178 s/epoch, 12.0 GB.
- **vs E2 (same recipe, no time shift): 94.18 → 94.07 % (−0.11 pp)** with timestamps (word-centred window), about
  2 clips. The paired test needs best.pt.
- Top confusions: article pairs again (القوات/قوات, المجلس/مجلس, الرئيس/رئيس), على/عن.
- Open: the full-clip (no-timestamp) score, where the shift is meant to help (E2: 92.10 %).

**E2_c28: best.pt added; window evaluation and paired test (laptop, val only).**
- The user added best.pt and predictions.npz to `runs/E2_c28_official_s1_full/`. predictions.npz (at the run-folder
  top level) was moved into `eval_val_best/` after checking: (1873, 100) logits, top-1 0.94074 = metrics.json.
  best.pt: run id matches, epoch 30, val 0.94074.
- Window evaluation (`src.eval_windows --merge`; console `eval_console_full_e5b_e2c28.log`):
  word-centred 94.07 (sanity check passed), fixed centre 92.04, **full clip (no timestamps) 92.95**.
- **McNemar vs E2 on the same val clips** (`src.eval_test --split val --dry_run --compare`):
  - with timestamps: 94.07 vs 94.18, −0.11 pp [−0.96, +0.75]; only E2_c28 right 32, only E2 right 34; p = 0.90.
  - no timestamps: 92.95 vs 92.10, **+0.85 pp** [−0.16, +1.87]; only E2_c28 right 55, only E2 right 39; p = 0.12.
  - Read: the time shift costs nothing with timestamps and shrinks E2's full-clip loss (−2.08 → −1.12 pp), but the
    gain is not significant with one seed.
- Time 87.9 min (176 s/epoch), peak memory 12.0 GB (from the earlier entry).

**Full E5b result, seed 1 (C37; Colab T4, 0 resumes).**
- Source: `runs/E5b_c4_kd_official_s1_full/` (complete run folder; no DIVERGED.txt). Report rebuilt locally:
  `reports/results/E5b_c4_kd_official_s1_full/E5b_full.md`. Project commit f2960b0d; training-code fingerprint 561a8708….
- Teacher: `teacher_revision.json` sha256 e579684f5123… (the verified E4 file), best epoch 15. Saved config: boundary_aug
  with the written-out span, time_shift_max 3, KD alpha 0.5 / T 4 / teacher seed 1, as planned.
- Val, best.pt = epoch 26: **top-1 95.68 %**, top-5 99.52 %, macro F1 95.57 %. Final epoch 95.46 %.
  - No divergence: 76.94 % after epoch 1, 91.14 % at epoch 8.
- Time: 88.6 min of logged epochs, mean 177 s/epoch; peak memory 12.01 GB (T4 16 GB).
- Window evaluation (`src.eval_windows --merge`; word-centred + true 95.68 = its own val, sanity check passed):

| window | true boundary | average span | all-zero boundary |
|---|---|---|---|
| word-centred | 95.68 | 94.66 | 73.14 |
| fixed centre | 95.41 | 94.23 | 70.32 |
| full clip | 95.36 | **94.13** (no timestamps) | 71.01 |

- **McNemar vs plain C4 (E3_lrw_boundary_official_s1_full_c4aug), same val clips:**
  - with timestamps: 95.68 vs 95.57, +0.11 pp [−0.53, +0.75]; only E5b right 20, only C4 right 18; p = 0.87.
  - average span: 94.66 vs 94.23, +0.43 pp [−0.37, +1.23]; only E5b right 34, only C4 right 26; p = 0.37.
  - no timestamps: 94.13 vs 93.97, +0.16 pp [−0.59, +0.96]; only E5b right 30, only C4 right 27; p = 0.79.
  - Read: KD adds nothing measurable to the C4 model. The same was true for plain E3 (E5 vs E3, p = 0.27).
- Extra comparison, E5b vs E5 (same KD, C4 augmentation on vs off):
  - with timestamps: −0.91 pp [−1.66, −0.16]; only E5b right 17, only E5 right 34; p = 0.024;
  - no timestamps: +6.57 pp [+5.29, +7.96]; 148 vs 25; p = 2e-22.
  - The C4 trade-off (a little with timestamps for a lot without) holds with KD too.
- All-zero boundary: E5b keeps 70–73 % (C4: 78–82 %, plain E3 / E5: 12–31 %).
- **Standing without timestamps (val, one seed each):** E5b 94.13 ≈ E3 + C4 93.97 > E2_c28 92.95 > E2 92.10 >
  E3 88.20 > E5 87.56. E5b vs C4 is not significant; C4 vs E2 was (p = 0.0009).
- Recommendation: E3 + C4 stays the app model. E5b is no better and needs the teacher (more moving parts for no
  measured gain).

### 2026-12-21 - FINAL TEST EVALUATION (official split, once per model; requested by the user)

- What: `src.eval_test --split test` on the 8 official-split video models, each with its own best.pt (selected on
  val; nothing chosen on test). Order: Baseline, E1, E2, E2_c28, E3, E3 + C4, E5, E5b. All seed 1.
- Test windows built first: `src.data.build_eval_windows --split official --part test`.
  - 1,861 clips; average span from the official train split (0.3287–0.7769 s, the same as val);
  - word-centred true boundaries equal the training cache (sanity check passed).
- No test results or ledger existed before this call. All 20 evaluations are in `runs/test_eval_ledger.csv` (date,
  run, condition, best.pt sha256, epoch, top-1, forced = False), 2026-12-21 13:09–13:12. Console:
  `reports/results/final_eval/test_eval_console.log`.

**Test top-1 % (n = 1,861):**

| model | with timestamps | average span | **no timestamps** | val with / without timestamps |
|---|---|---|---|---|
| Baseline (Daou VO reproduction, 30 ep) | 83.88 | — | 82.05 | 85.26 / 83.40 |
| E1 random init | 86.51 | — | 85.49 | 88.57 / 87.29 |
| E2 LRW video init | 92.91 | — | 89.90 | 94.18 / 92.10 |
| E2_c28 (+ time shift) | 93.28 | — | 91.35 | 94.07 / 92.95 |
| E3 (+ boundary input) | 94.95 | 85.98 | 86.78 | 96.16 / 88.20 |
| E3 + C4 | 93.77 | 92.15 | 91.72 | 95.57 / 93.97 |
| E5 (E3 + KD) | **95.06** | 85.44 | 86.35 | 96.58 / 87.56 |
| E5b (C4 + KD) | 94.20 | 92.48 | **92.48** | 95.68 / 94.13 |

**Paired tests on test** (exact McNemar, paired bootstrap 95 % CI; `src.eval_test --compare`; console
`test_compare_console.log`; files `reports/results/final_eval/compare_*_test.csv/json`):
- **E1 vs Baseline:** +2.63 pp [+1.24, +4.03], p = 0.0004 (with timestamps); +3.44, p = 6e-6 (without).
- **LRW init, E2 vs E1:** +6.39 pp [+5.05, +7.74], p = 3e-21; without timestamps +4.41, p = 2e-10.
- **Boundary input, E3 vs E2:**
  - with timestamps +2.04 pp [+1.07, +3.01], p = 8e-5;
  - **without timestamps −3.12 pp [−4.57, −1.67], p = 3e-5**: plain E3 is worse than E2 when the boundary is
    not known.
- **KD, E5 vs E3:** +0.11 pp [−0.70, +0.86], p = 0.89; without timestamps −0.43, p = 0.45. Not significant (as on val).
- **C4 augmentation vs plain E3:**
  - with timestamps −1.18 pp [−2.04, −0.32], p = 0.012;
  - average span +6.18, p = 3e-19;
  - **without timestamps +4.94 pp [+3.60, +6.34], p = 8e-13**.
- **C4 vs E2:** with timestamps +0.86, p = 0.10; **without timestamps +1.83 pp [+0.75, +2.96], p = 0.0015**.
- **KD on top of C4, E5b vs C4:** +0.43 (p = 0.33), average span +0.32 (p = 0.53), without timestamps +0.75
  [−0.11, +1.61] (p = 0.11). Not significant.
- **Time shift on E2, E2_c28 vs E2:** with timestamps +0.38, p = 0.48; **without timestamps +1.45 pp
  [+0.43, +2.53], p = 0.010** (on val +0.85, p = 0.12).
- **C4 vs E2_c28:** +0.48 (p = 0.34), without timestamps +0.38 (p = 0.53). Not significant.
- **E5b vs E2_c28:** +0.91 [0.00, +1.88] (p = 0.075); without timestamps +1.13 [0.00, +2.26] (p = 0.057). Borderline.

**Reading:**
- Every model loses 0.79–2.06 pp from val to test with timestamps (E2_c28 −0.79 … E1 −2.06; E3 96.16 → 94.95). This
  is expected: val chose the best epoch.
- The ranking is the same except E2 / E2_c28, which swap places (val 94.18 / 94.07, test 92.91 / 93.28; the
  difference is not significant either way).
- vs Daou et al. 2025 (85.85 % test, official split; 2000 epochs in the paper): E3 94.95 and E5 95.06 are +9.1 /
  +9.2 pp. The 30-epoch Baseline reproduction gets 83.88.
- Without timestamps, the best models are E5b 92.48, E3 + C4 91.72 and E2_c28 91.35; their pairwise differences are
  not significant. All three beat E2 (89.90) and plain E3 (86.78).
- One seed per model: the CIs cover test-set sampling, not training-seed variation.
- **Test is now spent:** further tuning must not use these numbers. A re-run needs --force and is recorded in the ledger.
- Outputs:
  - `reports/results/final_eval/summary_test.csv/.md`;
  - per run/condition `runs/<run>/eval_test_best_<condition>/`;
  - assets refreshed: `reports/results/assets/report_assets.md`, `model_table.csv`, `ablation_test.png`.

### 2026-12-21 - Speaker-independent C4 run and speaker-grouped C4 CV (Colab T4; built and smoke-tested, not run)

Requested by the user. Nothing in this entry is evaluated on any test split. All new options default to the old
behaviour: the official full runs and their resume checks are unchanged (`src/train.py` not edited).

**C39. E3_c4aug_spk = the C4 recipe on the speaker-independent split (`configs/E3_c4aug_speakerindep_full.yaml`).**
- Recipe: as E3_c4aug_full — video+boundary init, boundary input, C27 (p 0.5, half of them the mean span, the rest
  the true boundary jittered ±0.1 s) and C28 (shift ±3 frames).
- Training settings: seed 1, 30 epochs, batch 32, lr 6e-4, dropout 0.2, wd 0.01, mixup 0.4, LS 0.1, no teacher.
- Split: `splits/split_speaker_independent.csv`, val only.
- **Run id: `E3_c4aug_speakerindep_speaker_s1_full`**, not the requested `E3_c4aug_speakerindep_s1_full`.
  - `src.train` always puts the split in the run id.
  - Changing that would mean editing train.py, which the resume fingerprint forbids.
- **Span changed:** the C27 span (and the "average span" eval) = mean word start/end over the **speaker-split train**
  rows, 0.32513 / 0.78000 s (14,761 clips).
  - Why: the official-train mean (0.32869 / 0.77690) includes clips of the speaker val/test clusters.
  - It is pinned in the config so the saved config does not change at resume.
  - `src.full_check` recomputes it from the split's train rows.
  - `build_eval_windows --split speaker` uses the same span.
- **Speaker check** (`src.full_check`, every Colab start; `split_counts.json` in the run folder):
  - It asserts that no speaker cluster is shared between train, val and test, on the split file and on the cache rows.
  - Counts in the cache:
    - train: 14,761 clips, 100 words (96–172 per word), 32 clusters (largest 3,035 / 2,503 / 1,153; 12 clusters
      under 30 clips);
    - val: 1,818 clips, 100 words (9–33 per word), 3 clusters (840 / 579 / 399);
    - test: 2,104 clips, 100 words (9–37 per word), 1 cluster (cluster 2).
  - Unbalanced: val is 3 people-clusters, so val scores carry speaker variance, not only clip variance.
  - Clusters come from face embeddings (P7), not true speaker ids.
- **Code changes:**
  - `src/full_check.py`: per-experiment `split`, `check_speaker_split`, `--split_only`.
  - `src/full_report.py`: speaker counts, a split table, and a table of the three val conditions.
  - `scripts/full_run.sh`: passes the experiment's split; for speaker runs it runs
    `src.eval_test --split val` before the report. The other experiments are unchanged; `check_config` passes for
    all 7.
- **Val windows:** `cache_eval/speaker_val` built on the laptop (1,818 clips, 976 MB; word_centred_true equals the
  training cache). It must be uploaded to Drive.
  - `scripts/colab_setup.sh`: new `EVAL_WINDOWS` variable (copies the named cache_eval folders; default none).
- **Smoke test** (laptop: 300 clips, 1 epoch, removed after):
  - training on the speaker split works;
  - the three val conditions work (`eval_test --split val --dry_run`);
  - the report's split and condition sections render.
  - The smoke rows were removed from `summary_val_dryrun.csv/.md` afterwards.
- Colab: `colab/E3_c4aug_spk_full_colab.ipynb`, ~1 h 35 min.

**C40. Speaker-grouped 5-fold CV of the C4 recipe (`src/cv.py`, `scripts/cv_c4aug.sh`, `colab/CV_c4aug_colab.ipynb`).**
- This replaces the C35 plan (clip-stratified folds, last-epoch model, one condition), which never ran. The script
  and notebook were rewritten; `src.cv` defaults are unchanged.
- Pool and recipe:
  - official train+val only (16,822 clips; test held out);
  - `configs/E3_c4aug_full.yaml` (C27 + C28), `--set name=E3_c4aug`;
  - seed 1, 12 epochs/fold, batch 32, lr 6e-4, dropout 0.2, wd 0.01, mixup 0.4, LS 0.1.
- **Grouping by speaker is possible**, so the folds are grouped (`--group_by speaker_balanced`).
  - Whole speaker clusters go into one fold, largest first, into the fold whose per-word counts stay closest to 1/5.
  - Why not sklearn's StratifiedGroupKFold: it gave held-out folds of 966–6,948 clips with these unbalanced clusters.
  - Folds (held-out clips, clips/word, clusters):

    | Fold | Held-out clips | Clips/word | Clusters |
    |---|---:|---|---|
    | 0 | 3,279 | 13–48 | 0, 13, 22, 29, 31 |
    | 1 | 3,322 | 20–49 | 1, 10, 14, 19, 34 |
    | 2 | 3,399 | 17–52 | 2, 7, 12, 18, 25, 32, 33 |
    | 3 | 3,380 | 4–51 | 3, 6, 9, 15, 16, 21, 24, 26, 27 |
    | 4 | 3,442 | 21–69 | 4, 5, 8, 11, 17, 20, 23, 28, 30, 35 |

  - All 100 words are in every fold. Disjointness is asserted per fold.
- **Selection: `--select best --keep_best`.**
  - best.pt per fold is chosen on the fold's own held-out part, as requested; last.pt is deleted when the fold is done.
  - **Caveat:** the same clips choose the epoch and score it, so CV scores are slightly optimistic. The earlier C35
    note about this still holds.
- **`--fold_span`:** C27 span and average-span conditions = mean span of the fold's TRAIN rows (0.3271–0.3304 /
  0.7759–0.7781 s). This removes the small leak noted in C35.
- **`--conditions`:** every fold is scored in three conditions, written to `<fold run>/eval_heldout_<cond>/`:
  - with_timestamps (true boundary);
  - avg_span;
  - no_timestamps (full clip + average span).
- **Full-clip frames:** `src/data/build_cv_windows.py` (new) stores only the frames outside the cached 29-frame
  window. The full clip and the cache share the same 25 fps grid.
  - Size: 37,433 extra frames, 330 MB instead of ~5 GB.
  - Check: the rebuild equals `cache_eval/full_clip_frames.npy` for all 1,873 official val clips, and a direct build
    for 200 train clips.
  - One train clip needs 1 edge-padded frame (same rule as build_eval_windows).
  - The data must be uploaded to Drive: `cache_eval/official_trainval`.
- **Outputs:**
  - `cv_summary.csv`: per fold × condition, plus mean/std of top-1, top-5 and macro P/R/F1;
  - `cv_summary.json`;
  - `cv_folds_bar.png`: fold-by-fold bars per condition, with mean ± std;
  - `cv_plot.png`: curves;
  - `pooled_<cond>/`: confusion matrix over all held-out clips, per-word accuracy, confused pairs.
- **Resume:** a fold checkpoints every epoch and resumes from last.pt, and finished folds are skipped. A fold that
  finished training but not scoring is only scored (tested).
- The time per fold is printed and stored in `fold<f>.json`.
- **Smoke test** (laptop: fold 0, 1 epoch, 10 % of the pool = 1,700 clips): all outputs written; the true-boundary
  score equals train_run's held-out score; the script deletes the smoke folders. The Colab notebook runs this smoke
  test first.
- Estimate: ~36 min/fold on a T4, ~3 h total.
- 26 unit tests pass.

**Full E3_c4aug_spk result, seed 1 (C39; Colab T4, 0 resumes; run `E3_c4aug_speakerindep_speaker_s1_full`).**
- Source: the Colab console output and the report pasted by the user (2026-12-21).
  - The local copy of `runs/E3_c4aug_speakerindep_speaker_s1_full/` is an older Drive snapshot: train_log to epoch
    24, last.pt epoch 23, best.pt epoch 22, empty eval folders.
  - It must be replaced with the finished Drive folder (and the results zip) before anything is computed from local
    files.
  - The notebook's saved outputs (`colab/E3_c4aug_spk_full_colab_done.ipynb`) were extracted verbatim to
    `reports/results/E3_c4aug_speakerindep_speaker_s1_full/from_colab_notebook/`: console logs (all 30 epochs + the
    three conditions), report md, curves, val confusion PNG.
  - Nothing was recomputed: the local best.pt is epoch 22, not the run's epoch-28 best.pt.
  - **Drive was full (user, 2026-12-21):** the writes after ~epoch 23–24 never reached Drive, even though the console
    reported them. Lost: best.pt epoch 28, summary.json, the final train_log, the eval_val_best*/ files (per-word,
    confusion CSV, predictions) and the results zip.
  - What remains:
    - the local folder = the last state Drive held (log to epoch 24, last.pt epoch 23, best.pt epoch 22 = 89.05 %
      val);
    - the notebook outputs.
  - The numbers in this entry are real (printed by the run itself) but cannot be re-derived from saved files.
  - No speaker-split test evaluation is possible for the epoch-28 model.
- Speaker check on Colab: no shared cluster; train 14,761 / val 1,818 / test 2,104 clips (the C39 counts).
- Training: 30 epochs, 101.1 min of logged epochs (188–238 s/epoch), 6,326 s with evaluation; peak 4.11 GB after
  epoch 1.
- Val top-1 by epoch:

  | Epoch | 1 | 3 | 8 | 12 | 18 | 22 | 28 (best) | 30 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Val top-1 | 61.3 | 80.8 | 84.7 | 86.5 | 87.4 | 89.05 | **89.16** | 89.05 |

  - There was a new best in the last 3 epochs, but the gain from epoch 22 to 28 is only +0.11 pp, so it has nearly
    plateaued.
- **Val on best.pt (epoch 28), speaker val = 3 unseen clusters, n = 1,818:**

  | Condition | Top-1 | Top-5 | Macro P | Macro R | Macro F1 |
  |---|---:|---:|---:|---:|---:|
  | true boundary | **89.16** | 98.24 | 90.24 | 88.84 | 88.95 |
  | average span (speaker-train span 0.3251–0.7800 s) | 86.41 | 96.53 | 87.38 | 86.14 | 85.96 |
  | full clip + average span (no timestamps) | **85.75** | 96.81 | 86.73 | 85.41 | 85.23 |

- **Against the same recipe on the official split** (E3_c4aug_full, official val, epoch 26):
  - true boundary 95.57 → 89.16 (−6.4 pp);
  - average span 94.23 → 86.41 (−7.8);
  - full clip + average span 93.97 → 85.75 (−8.2).
  - Reading: on speakers not seen in training, accuracy is ~6–8 pp lower. That gap is the speaker-overlap benefit in
    the official split (official val/test share speakers with train).
  - Caveats:
    - different val sets (3 clusters vs the official val), one seed, clusters from face embeddings (P7);
    - no significance test, because the val clips differ.
- **Cost of not having timestamps:**
  - speaker split −3.41 pp (89.16 → 85.75);
  - official split −1.60 pp (95.57 → 93.97);
  - so the boundary helps a little more on unseen speakers.
- Test (speaker cluster 2, 2,104 clips) not evaluated.
- Outputs (Drive):
  - `runs/E3_c4aug_speakerindep_speaker_s1_full/`;
  - `reports/results/E3_c4aug_speakerindep_speaker_s1_full/` (E3_c4aug_spk_full.md, curves, results zip);
  - `reports/results/final_eval/summary_val.csv/.md`.

### 2026-12-21 - E3_c4aug_spk finished on the laptop (resume after the Drive-full loss)

**C41. Resume check (`src/e1_full_check.prepare`, used by every full run) made OS-independent.**
- Why: resuming the Colab run on the laptop was refused twice, for reasons that are not real changes.
  - (1) "training code changed": the Windows checkout (core.autocrlf=true) has CRLF bytes, Colab has LF.
    - git shows no diff from the run's commit 2b9554b.
    - LF-normalised, the hash equals the run's `train_sha256` 561a8708…
  - (2) "settings changed": the only difference was `_config_file` `configs/…` vs `configs\…`.
- Change:
  - the code hash now LF-normalises CRLF before hashing;
  - the config comparison normalises the `_config_file` path separator.
- All Colab-started runs hashed LF files, so their stored hashes stay valid. Nothing else is relaxed: any real code,
  config, cache-index or TCN change still stops a resume.
- `src/train.py` is unchanged. 34 unit tests pass.

**Laptop resume of `E3_c4aug_speakerindep_speaker_s1_full`.**
- Starting state = the last state Drive held:
  - train_log epochs 1–24; last.pt epoch 23; best.pt epoch 22 (val 89.05 %).
  - The log row for epoch 24 was removed, because last.pt does not contain it.
  - The original log and config are kept in `reports/results/E3_c4aug_speakerindep_speaker_s1_full/drive_snapshot/`.
- Resume check: "resuming after epoch 23, best epoch 22".
- Epochs 24–30 run on the RTX 4060 laptop: same config, RNG state restored from last.pt, then the three val
  conditions and the report (`SEED=1 bash scripts/full_run.sh E3_c4aug_spk`).
- **This is a different continuation from the lost Colab epochs 24–30** (different GPU, cudnn non-determinism), so
  its numbers are reported separately below. The Colab numbers above stay as the record of the original run.

**Laptop-finished result (seed 1; Colab epochs 1–23 + RTX 4060 epochs 24–30, 1 resume).**
- Epochs 24–30 on the laptop: val top-1 88.12 / 88.61 / 88.50 / 88.78 / 88.45 / 88.17 / 88.39; 253 s/epoch.
- No epoch beat 89.05 %, so **best.pt is still the Colab epoch-22 checkpoint**. This is a different model from the
  lost Colab epoch-28 best.pt (89.16 %).
- Run time: 30.5 min including evaluation.
- **Val on best.pt (epoch 22), n = 1,818** (`src.eval_test --split val`, laptop):

  | Condition | Top-1 | Top-5 | Macro F1 |
  |---|---:|---:|---:|
  | true boundary | **89.05** | 97.96 | 88.59 |
  | average span | 85.86 | 96.70 | 85.28 |
  | full clip + average span | **85.20** | 96.53 | 84.67 |

- Against the lost Colab epoch-28 numbers (89.16 / 86.41 / 85.75): −0.11 / −0.55 / −0.55 pp, i.e. 2–10 clips of
  1,818. That is within run-to-run noise (C-series seed gap 0.59 pp). The conclusions of the Colab entry are
  unchanged:
  - −6.5 / −8.4 / −8.8 pp against the official-split C4 run;
  - −3.85 pp for losing the timestamps (official split −1.60).
- **One-clip check:** train_run's own final eval of the same best.pt gives 89.11 (1,620/1,818), eval_test 89.05
  (1,619). Exactly one clip (cache row 18349) differs: its top two logits tie in fp16 (4.4453 vs 4.4453), and the
  largest logit difference over all clips is 0.0078. So this is AMP rounding (different batch composition), not a
  bug. The table above uses eval_test's numbers, which equal the logged epoch-22 val score.
- **Files (local, complete):**
  - `runs/E3_c4aug_speakerindep_speaker_s1_full/`: summary.json, train_log.csv (30 epochs: 1–23 Colab T4, 24–30
    laptop), best.pt epoch 22, last.pt;
  - `eval_val_best*/`: metrics, per-word accuracy, confusion CSV/PNG, confused pairs, predictions;
  - `reports/results/E3_c4aug_speakerindep_speaker_s1_full/`: E3_c4aug_spk_full.md, curves, results zip.
  - The report's GPU line says RTX 4060 (from the resume) and "1 resume".
- Test (speaker cluster 2, 2,104 clips) is still not evaluated.

**Speaker-split TEST evaluation of E3_c4aug_spk (once; requested by the user, 2026-12-21 17:56; ledger rows written).**
- Windows: `build_eval_windows --split speaker --part test`.
  - 2,104 clips, speaker cluster 2 only; span = speaker-train mean 0.3251–0.7800 s.
  - word_centred_true equals the training cache; 4 edge-padded frames in fixed_centre (not used), 0 in the full clip.
- Model: best.pt epoch 22 (sha256 7609716163cb…), chosen on speaker val. Nothing was selected on test.

  | Condition | Top-1 | Top-5 | Macro P | Macro R | Macro F1 |
  |---|---:|---:|---:|---:|---:|
  | true boundary | **81.84** | 94.77 | 85.00 | 81.69 | 81.34 |
  | average span | 77.71 | 93.06 | 81.09 | 77.79 | 77.17 |
  | full clip + average span (no timestamps) | **77.80** | 92.59 | 81.85 | 77.85 | 77.25 |

- **Reading:**
  - **Val → test drop:** −7.2 / −8.2 / −7.4 pp (val 89.05 / 85.86 / 85.20). On the official split the same recipe
    dropped only −1.8 pp (95.57 → 93.77).
    - The test set is ONE speaker cluster, and val is 3 others. So these scores depend heavily on who that one
      person-cluster is (lighting, face, articulation). One cluster = one sample of "a new speaker"; the true spread
      over new speakers is unknown.
  - **Against the same recipe on the official test** (93.77 / 92.15 / 91.72): −11.9 / −14.4 / −13.9 pp.
    - This is the honest cost of speaker overlap in the official split.
    - Not a paired test: different clips.
  - **Losing timestamps:** −4.0 pp on test (81.84 → 77.80; official −2.05). Average span and full clip are
    equal here (77.71 vs 77.80).
  - **Not comparable to Daou et al. (85.85):** that is the official split, with shared speakers.
- **Test is spent for this split too:** a redo needs --force and is ledgered.
- Outputs:
  - `runs/E3_c4aug_speakerindep_speaker_s1_full/eval_test_best_<condition>/`;
  - `reports/results/final_eval/summary_test.csv/.md` (row added);
  - `test_eval_console.log` (appended).

**Summary of the E3_c4aug_spk run (what happened, for the write-up):**
1. **Colab, 30 epochs, no resumes.** The best val was 89.16 % at epoch 28 (86.41 / 85.75 without the true boundary).
   - Drive was full, so every write after ~epoch 23 failed silently while the console reported success.
   - Lost: best.pt epoch 28, summary, the val-condition files, the report.
   - The numbers survive only in the notebook outputs (extracted to `.../from_colab_notebook/`).
2. **Drive kept:** log to epoch 24, last.pt epoch 23, best.pt epoch 22 (89.05 %).
3. **Laptop resume** after removing the epoch-24 log row (no matching checkpoint).
   - The resume check first refused, for CRLF line endings and the `\` vs `/` path separator. Both were fixed without
     relaxing real checks (C41).
   - Epochs 24–30 on the RTX 4060 peaked at 88.78 %, so best.pt stayed epoch 22.
4. **Final record for this run** = epoch-22 model:
   - val 89.05 / 85.86 / 85.20;
   - test 81.84 / 77.71 / 77.80.
   - The Colab epoch-28 val numbers are kept as the original run's record; they differ by ≤ 0.55 pp.
5. **Lesson:** check Drive free space before a Colab run (the CV needs ~2 GB). Possible guard: colab_setup.sh
   stops when Drive is too full. Not added yet.

### 2026-12-21 - Speaker-grouped 5-fold CV of the C4 recipe: results (C40; Colab T4, 0 resumes)

- **Source:** six Drive zips placed by the user in `CV runs/`. Each was tested (`unzip -t`, no errors), unpacked
  into `runs/` and checked file by file (31 + 5 × 34 files). Then the zips and the empty folder were deleted.
  - `runs/cv_E3_c4aug_spkbal_k5/`: cv_summary.csv/json, folds.csv, fold0–4.json, cv_folds_bar.png, cv_plot.png,
    pooled_<cond>/.
  - `runs/cv_E3_c4aug_spkbal_k5_official_s1_f0..f4/`: best.pt, config, train_log, data_indices, eval_heldout_*.
- **Setup (as planned in C40, checked in the saved configs):**
  - pool: official train + val, 16,822 clips; official test never used;
  - C4 recipe: `lrw_boundary` init, boundary input, C27 boundary_aug (p 0.5 / p_fixed 0.5 / ±0.1 s) + C28 shift ±3;
  - training: lr 6e-4, bs 32, LS 0.1, mixup 0.4, dropout 0.2, wd 0.01, seed 1, **12 epochs per fold** (not 30);
  - folds: speaker_balanced (whole clusters); best.pt chosen on the fold's held-out part; span from the fold's train rows.
  - Hardware: Colab T4, torch 2.14.1; 36–40 min per fold (418–423 steps/epoch); no resumes.
- **Checks (laptop, CPU only, from the saved files; no model was run; all passed, 0 failures):**
  - **Fold membership and data use:**
    - every fold's train / held-out rows equal the folds recomputed by `src.cv.balanced_group_folds`;
    - no speaker cluster is on both sides of any fold;
    - no official test clip is used;
    - every pool clip is held out exactly once.
  - **Config and span:**
    - all fold configs are identical apart from the span;
    - each fold's C27 span = the mean word span of its own train rows (0.3271–0.3304 / 0.7759–0.7781 s), and the
      avg-span conditions use the same span.
  - **Checkpoint and logs:**
    - best epoch = first maximum of the logged held-out curve = summary.json = best.pt = fold json;
    - best.pt run ids match; last.pt was deleted as designed.
  - **Metrics:**
    - every condition's top-1/top-5/macro P/R/F1, recomputed from predictions.npz, equals metrics.json and the
      fold json;
    - train_run's own held-out eval gives identical predictions to the with_timestamps condition;
    - the mean / sample std (ddof 1) in cv_summary and the pooled_<cond>/ metrics were recomputed and match.
- **Results** (held-out top-1 %, best.pt per fold):

  | Fold | Held-out clips | Clusters | Best ep | True boundary | Average span | No timestamps (full clip + avg span) |
  |---|---:|---|---:|---:|---:|---:|
  | 0 | 3,279 | 0, 13, 22, 29, 31 | 10 | 91.74 | 88.66 | 88.50 |
  | 1 | 3,322 | 1, 10, 14, 19, 34 | 10 | 90.82 | 87.48 | 87.27 |
  | 2 | 3,399 | 2, 7, 12, 18, 25, 32, 33 | 11 | 85.44 | 83.32 | 82.79 |
  | 3 | 3,380 | 3, 6, 9, 15, 16, 21, 24, 26, 27 | 12 | 91.09 | 88.76 | 88.22 |
  | 4 | 3,442 | 4, 5, 8, 11, 17, 20, 23, 28, 30, 35 | 12 | 88.29 | 84.98 | 85.04 |
  | **Mean ± std** | | | | **89.48 ± 2.61** | **86.64 ± 2.40** | **86.36 ± 2.42** |
  | t 95 % CI of the mean (df 4) | | | | 86.23–92.72 | 83.66–89.62 | 83.36–89.37 |

  - Other metrics (mean ± std, true / avg span / no timestamps):
    - top-5 98.13 ± 0.76 / 96.99 ± 0.85 / 96.94 ± 0.89;
    - macro F1 89.22 ± 2.71 / 86.00 ± 2.40 / 85.76 ± 2.46.
  - Pooled over all 16,822 held-out clips: 89.45 / 86.61 / 86.34.
- **Paired condition tests** (pooled held-out clips; exact McNemar, bootstrap 10,000 resamples, seed 0):
  - true boundary − no timestamps: +3.11 pp [+2.76, +3.46], 716 vs 193 discordant, p = 3e-71. Same sign in all
    5 folds (+2.65 … +3.55).
  - true boundary − average span: +2.84 pp [+2.50, +3.17], p = 3e-63; all folds positive.
  - average span − full clip: +0.27 pp [+0.06, +0.49], p = 0.013, but not the same sign in every fold
    (−0.06 … +0.53). Window placement matters little once the span is approximate.
- **Selection optimism:** best-epoch-on-held-out mean 89.48 vs last-epoch mean 89.34 (± 2.56), i.e. **+0.13 pp**.
  The bias from choosing the epoch on the scored clips is small here.
  - Curves were nearly flat at the end (best epoch 10–12 of 12), so the 12-epoch budget is close to converged
    for this schedule.
- **Reading:**
  - **New-speaker accuracy of the C4 recipe:** about 89.5 % with true timestamps and about 86.4 % without, with a
    fold-to-fold std of about 2.5 pp.
    - This agrees with the single speaker-split run (C39: val 89.05 / 85.20, 3 clusters).
    - It sits between that run's val and its one-cluster test (81.84 / 77.80).
  - **Speaker variance dominates:** over the 20 clusters with ≥ 100 clips, per-cluster accuracy ranges 81.3–94.0 %
    (true boundary; sd 3.7) and 77.9–92.5 % (no timestamps).
    - **Cluster 2** (= the speaker-split test cluster) is among the hardest: 82.6 / 79.3 % in CV.
    - So the speaker-split test (81.84 / 77.80) was a hard speaker, not a broken run.
    - Fold 2, which holds cluster 2, is the weakest fold (85.44 / 82.79).
    - The 16 tiny clusters (117 clips in total) score about 40 %. They are too small to read anything from.
  - **Against the official split** (same recipe, 30 epochs, shared speakers):
    - official val 95.57 / 93.97 and official test 93.77 / 91.72, against CV 89.48 / 86.36;
    - so about −4 to −6 pp from removing speaker overlap.
    - Caveat: CV has fewer training clips (~13.4k vs 14,949) and 12 vs 30 epochs, so part of the gap is budget.
      Different clips: not a paired test.
  - **Cost of losing timestamps on unseen speakers:** −3.1 pp (official val: −1.6, official test: −2.05).
  - Top pooled confusions (no timestamps): القوات/قوات 66, المجلس/مجلس 45, الرئيس/رئيس 43, على/عن 34 — the same
    article pairs as the official runs.
- **Caveats:**
  - one seed;
  - the epoch was selected on the held-out fold (+0.13 pp measured);
  - clusters are face-embedding pseudo-speakers (P7);
  - 12-epoch folds are not the 30-epoch full recipe;
  - 5 fold means give a wide t-interval (±3.2 pp).
- No test split of any kind was touched by the CV.

### 2026-12-21 - App ("Shafah") made functional with the trained checkpoints (C42; no training, no test evaluation)

**C42. Real inference in `app/` for all 8 trained visual models.** No training change; `src/` and `third_party/` are untouched.
- **Why:**
  - The teammate's app had real-inference hooks, but every model had `real_inference_available: false`.
  - It had no E3 + C4, E5b or E2_c28, and an empty results registry.
  - Without timestamps it used a motion heuristic that was never evaluated.
- **Models** (`app/data/models.json`): E5b (default), E3_C4, E5, E3, E2_C28, E2, E1, E_Baseline. E4 is excluded.
  - Each entry points at `runs/<run>/best.pt`.
  - That run's `config.json` is checked: boundary flag, architecture, no zero-boundary ablation. The weights are
    loaded strictly.
  - Default = E5b, the best **validation** top-1 without timestamps (94.13 %). The choice was not made on test.
- **Input = the evaluated protocols of `src/eval_test.py`** (`app/services/preprocessing.py` `plan_model_input`):
  - The same `MouthCropper` crop is used, then 25 fps resampling by timestamp.
  - *Annotated / Manual timestamps*: 29 frames centred on the word + true boundary (= `src/data/windowing.window_frames`).
  - *No timestamps*: every 25 fps frame of the clip + the mean official-train span 0.329–0.777 s (= the
    `full_clip` + `fixed` eval windows).
  - Clips longer than 32 frames get 29 frames centred on the clip. The UI flags this as **not evaluated** and asks
    for manual timing.
  - The old provisional "automatic" centred interval is no longer passed to the models.
- **Windows DLL clash found and fixed.**
  - In the `lrwar` env, torch (Intel OpenMP) and the conda numpy/scikit-image/dlib stack (LLVM OpenMP) cannot
    share a process. Whichever loads second fails: `OMP: Error #15`, or WinError 127 on `fbgemm.dll`.
  - So mouth cropping now runs in a subprocess (`app/services/crop_worker.py`) that never imports torch. Crops are
    cached per file.
  - torch is imported before anything else in the app.
- **Results registry** (`app/data/research_results.json`) is now generated by `python -m app.tools.import_results`
  from the logged files: summary/val `metrics.json`, `runs/test_eval_ledger.csv` and the CV `cv_summary.json`.
  - It holds 9 runs, 23 test rows and 1 CV.
  - A new Research sub-tab, "Full runs · Test · CV", shows them.
  - The model selector shows each model's logged val and test top-1.
- **Dataset demo**: 10 official **validation** clips (`app/data/dataset_examples.json`, from
  `python -m app.tools.make_dataset_examples`).
  - Classes 0, 10, …, 90, each the lowest cache index, chosen blind to predictions.
  - The times come from the training index.
- **Checks (val only, no test clip run):**
  - On 59 val clips (16 non-25 fps), the app's crops equal `C:/lrwar/processed` **bit for bit**. Its frames and
    boundaries equal the training cache (with timestamps) and the eval windows (no timestamps). 0 fails.
  - On 12 val clips, all 8 models × 2 protocols: the app's top-1 = the logged `eval_val_best_*_dryrun` predictions
    12/12. Max |Δprob| ≤ 0.002 (app fp32 vs eval fp16).
  - App tests: 24 pass (18 updated + 6 new in `app/tests/test_real_inference.py`, incl. an E5b smoke test against
    the logged val predictions). Repo tests: 34 pass.
  - UI callbacks were driven end to end (dataset demo → predict, both timing modes → compare, 8 models, 0 failures).
  - The server answers HTTP 200 on launch.
- **Caveats:**
  - First prediction per video ≈ 15–20 s (dlib crop subprocess + model load). Later models on the same video take
    under 1 s.
  - Custom webcam / upload videos are outside LRW-AR conditions: face found per frame, framing, length. The app
    reports the protocol, frames fed and face-detection count, but accuracy there is unmeasured.

**C43. App UI fixes after the user's first real use (no model / training change).** Each bug was reproduced in
real Chrome (Playwright, scratch venv) with a fake webcam fed from a val clip, then fixed and re-checked there.
- **Webcam recordings were never registered.**
  - Cause: the handler was bound to the Video `input` event, which Gradio does not fire for webcam recordings or
    for the built-in trim. So Predict and the timing controls stayed disabled.
  - Fix: now bound to `change`.
- **Browser recordings are WebM with no duration and a nominal 1000 fps.**
  - Effect: the seek bar and the 25 fps resampling cannot use them.
  - Fix: WebM, variable-frame-rate or durationless files are converted once by ffmpeg to constant-25 fps H.264 MP4
    (fps filter = nearest frame by timestamp), and that file is shown in the player.
  - Clean constant-frame-rate MP4/MOV files (LRW-AR) are untouched, so the bit-exact parity from C42 still holds.
- **Dataset Demo: Predict did nothing.** Gradio serves the example from a cached (`muted_`) copy whose path did not
  match the registered file. Fix: dataset examples are identified by their registered state, and cached / muted copies
  count as the same file.
- **Unreadable UI.** The stylesheet is dark but Gradio drew light controls, giving dark-on-dark text. Fixes:
  - dark theme forced (`?__theme=dark`);
  - Upload / Webcam / Record / Trim / Cancel are now labelled, visible buttons;
  - player toolbar enlarged; no overflow onto the help text;
  - Predict / Reset moved to the top of the Prediction panel, with a 3-step guide;
  - model details collapsed.
- Reset now restores the default model (E5b), not E2.
- `run_app.ps1` / `run_app.bat` launchers added; the machine's PowerShell policy blocks unsigned scripts, so the .bat
  bypasses it.
- **Checked in the browser:**
  - upload → predict; webcam access → record → stop → predict;
  - manual timing by number box, slider and "Set Start from video";
  - trim → re-registered (0.92 s); Reset;
  - Dataset Demo → correct word; Compare (4 models); Research tab renders.
  - No console errors.
- **Tests:** 28 app tests pass (+4 in `app/tests/test_video_input.py`); repo tests 34 pass.
