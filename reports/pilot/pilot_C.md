# Pilot C: dropout + seed check, and timestamp-free evaluation

All numbers are read from `runs/pilot/`. Validation split only; the test split was not evaluated.

## 1. Pilot C (E3: LRW boundary init + boundary input, lr 6e-4, 8 epochs, 20 % subset, full val)

| run | best val top-1 (epoch) | val top-5 @best | final | still rising | s/epoch | val top-1 by epoch (%) |
|---|---|---|---|---|---|---|
| C1: dropout 0.1, seed 1 | 86.97 (8) | 98.08 | 86.97 | yes | 68 | 42.5, 71.3, 78.3, 82.7, 84.2, 85.7, 86.8, 87.0 |
| C2: dropout 0.2, seed 2 | 86.17 (8) | 97.81 | 86.17 | yes | 71 | 41.9, 69.9, 78.4, 83.7, 84.4, 84.6, 86.1, 86.2 |
| C3: dropout 0.2, seed 1, boundary augmentation p 0.5 | 85.48 (8) | 97.76 | 85.48 | yes | 72 | 44.1, 70.0, 76.7, 81.2, 84.4, 84.9, 85.3, 85.5 |
| C4: C3 + time shift ±3, seed 1 | 86.01 (8) | 98.24 | 86.01 | yes | 59 | 39.1, 68.4, 75.6, 80.7, 83.6, 84.6, 85.6, 86.0 |
| C4: C3 + time shift ±3, seed 2 | 85.37 (7) | 97.81 | 85.16 | yes | 59 | 35.9, 66.7, 77.7, 82.2, 82.8, 84.6, 85.4, 85.2 |
| Pilot B lr2: dropout 0.2, seed 1 (reference) | 86.76 (8) | 97.81 | 86.76 | yes | 49 | 46.6, 72.2, 78.3, 82.1, 84.5, 85.7, 86.1, 86.8 |

- **Seed noise** (same recipe, seed 1 vs 2): best val 86.76 vs 86.17 → |Δ| = **0.59 pp** (final epoch: |Δ| = 0.59 pp). Caveat: seed 1 ran on a Colab T4, seed 2 on the laptop RTX 4060, so the gap also includes hardware / non-deterministic cuDNN differences; it is a noise estimate for 'rerun the recipe', not pure seed noise.
- **Dropout 0.1 vs 0.2** (both seed 1): 86.97 vs 86.76 → Δ = +0.21 pp, inside the seed gap (0.59 pp). (C1 ran on the laptop, the reference on Colab.)

## 2. Timestamp-free evaluation (val, best.pt, 88x88 centre crop)

Window modes: **word_centred** = training input (29 frames centred on the CSV word centre); **fixed_centre** = 29 frames centred on the clip centre (no timestamps); **full_clip_centre** = all 29-32 frames of the clip (no timestamps). Boundary modes (E3 models): **true** = from CSV times; **zero** = all zeros; **fixed** = the mean train word span (0.329-0.777 s) for every clip. Only a no-timestamp window *and* a zero/fixed boundary is fully timestamp-free.

| model | boundary | word_centred top-1 / top-5 | fixed_centre top-1 / top-5 | full_clip_centre top-1 / top-5 |
|---|---|---|---|---|
| E2 (LRW video init, no boundary) - Pilot A | none | 79.07 / 94.82 | 74.59 / 93.01 | 76.13 / 93.43 |
| E3 lr 3e-4 - Pilot A (10 ep) | true | 86.12 / 98.18 | 84.57 / 97.70 | 84.89 / 97.81 |
| E3 lr 3e-4 - Pilot A (10 ep) | zero | 6.30 / 19.38 | 5.61 / 17.73 | 5.23 / 17.19 |
| E3 lr 3e-4 - Pilot A (10 ep) | fixed | 74.37 / 90.39 | 75.28 / 91.51 | 75.81 / 91.35 |
| E3 lr 3e-4 - Pilot B base (8 ep) | true | 85.00 / 98.08 | 82.75 / 97.22 | 84.09 / 97.54 |
| E3 lr 3e-4 - Pilot B base (8 ep) | zero | 4.91 / 13.77 | 4.86 / 13.77 | 4.59 / 13.08 |
| E3 lr 3e-4 - Pilot B base (8 ep) | fixed | 72.88 / 89.43 | 73.41 / 90.82 | 74.43 / 90.71 |
| E3 lr 6e-4 - Pilot B lr2 (8 ep) | true | 86.76 / 97.81 | 83.88 / 97.60 | 85.42 / 97.81 |
| E3 lr 6e-4 - Pilot B lr2 (8 ep) | zero | 10.62 / 27.98 | 9.29 / 24.93 | 9.40 / 24.08 |
| E3 lr 6e-4 - Pilot B lr2 (8 ep) | fixed | 76.56 / 91.40 | 76.78 / 91.83 | 77.84 / 92.10 |
| E3 trained with zero boundary - Pilot B boundary_off | zero (model) | 80.19 / 95.14 | 72.82 / 93.54 | 77.20 / 95.03 |
| E3 lr 6e-4 dropout 0.1 - Pilot C1 | true | 86.97 / 98.08 | 84.09 / 97.70 | 85.10 / 97.81 |
| E3 lr 6e-4 dropout 0.1 - Pilot C1 | zero | 12.28 / 34.12 | 11.05 / 31.34 | 10.52 / 30.06 |
| E3 lr 6e-4 dropout 0.1 - Pilot C1 | fixed | 78.16 / 91.14 | 78.11 / 92.21 | 79.12 / 92.42 |
| E3 lr 6e-4 seed 2 - Pilot C2 | true | 86.17 / 97.81 | 84.30 / 97.49 | 84.04 / 97.60 |
| E3 lr 6e-4 seed 2 - Pilot C2 | zero | 9.82 / 34.17 | 9.45 / 31.34 | 8.38 / 30.11 |
| E3 lr 6e-4 seed 2 - Pilot C2 | fixed | 74.59 / 90.66 | 75.55 / 91.30 | 75.55 / 91.19 |
| E3 lr 6e-4 + boundary augmentation - Pilot C3 | true | 85.48 / 97.76 | 81.21 / 96.80 | 83.72 / 97.60 |
| E3 lr 6e-4 + boundary augmentation - Pilot C3 | zero | 31.82 / 63.48 | 28.51 / 58.94 | 26.64 / 56.06 |
| E3 lr 6e-4 + boundary augmentation - Pilot C3 | fixed | 81.95 / 95.41 | 77.04 / 94.23 | 79.34 / 95.09 |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 1 | true | 86.01 / 98.24 | 85.21 / 98.02 | 85.37 / 98.02 |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 1 | zero | 11.75 / 29.31 | 11.59 / 29.04 | 10.14 / 26.32 |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 1 | fixed | 81.37 / 95.46 | 81.26 / 95.57 | 81.21 / 95.41 |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 2 | true | 85.37 / 97.81 | 84.94 / 98.02 | 85.21 / 97.92 |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 2 | zero | 17.57 / 38.87 | 17.19 / 39.19 | 15.48 / 36.09 |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 2 | fixed | 81.53 / 94.98 | 81.26 / 95.03 | 80.78 / 95.19 |

## 3. Dependence on the true timestamps

Reference = the training-time input (word_centred window + true boundary). Drop = reference − fully timestamp-free setting, in points of val top-1.

| model | reference | fixed_centre (best no-timestamp boundary) | full_clip_centre (best no-timestamp boundary) | drop: best timestamp-free |
|---|---|---|---|---|
| E2 (LRW video init, no boundary) - Pilot A | 79.07 | 74.59 (none) | 76.13 (none) | **+2.94 pp** (full_clip_centre, none) |
| E3 lr 3e-4 - Pilot A (10 ep) | 86.12 | 75.28 (fixed) | 75.81 (fixed) | **+10.30 pp** (full_clip_centre, fixed) |
| E3 lr 3e-4 - Pilot B base (8 ep) | 85.00 | 73.41 (fixed) | 74.43 (fixed) | **+10.57 pp** (full_clip_centre, fixed) |
| E3 lr 6e-4 - Pilot B lr2 (8 ep) | 86.76 | 76.78 (fixed) | 77.84 (fixed) | **+8.92 pp** (full_clip_centre, fixed) |
| E3 trained with zero boundary - Pilot B boundary_off | 80.19 | 72.82 (zero (model)) | 77.20 (zero (model)) | **+2.99 pp** (full_clip_centre, zero (model)) |
| E3 lr 6e-4 dropout 0.1 - Pilot C1 | 86.97 | 78.11 (fixed) | 79.12 (fixed) | **+7.85 pp** (full_clip_centre, fixed) |
| E3 lr 6e-4 seed 2 - Pilot C2 | 86.17 | 75.55 (fixed) | 75.55 (fixed) | **+10.62 pp** (fixed_centre, fixed) |
| E3 lr 6e-4 + boundary augmentation - Pilot C3 | 85.48 | 77.04 (fixed) | 79.34 (fixed) | **+6.14 pp** (full_clip_centre, fixed) |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 1 | 86.01 | 81.26 (fixed) | 81.21 (fixed) | **+4.75 pp** (fixed_centre, fixed) |
| E3 + boundary aug + time shift ±3 - Pilot C4 seed 2 | 85.37 | 81.26 (fixed) | 80.78 (fixed) | **+4.11 pp** (fixed_centre, fixed) |

## 4. Recommendation

**Seed noise.** Rerunning the Pilot B lr2 recipe with seed 2 gives 86.17 against 86.76: a 0.59 pp gap. The second
run was also on different hardware (laptop vs T4). The binomial SE of a difference at n = 1,873 is about 1.1 pp. So
differences under roughly 1 pp in these pilots are noise. Read the earlier Pilot B gaps in that light:
- wd ×2 (−0.11 pp): noise.
- dropout 0.3 (−1.28 pp): borderline.
- lr ×2 (+1.76 pp): probably real.
- lr ×0.5 (−6.3 pp), boundary off (−4.8 pp), E3 vs E2 (+7.1 pp): clearly real.

**Dropout.** 0.1 gives 86.97 against 86.76 at 0.2, +0.21 pp. That is well inside the seed gap, so there is no
evidence for changing it. Keep **dropout 0.2**, the released models' value.

**Timestamp dependence (val, best timestamp-free setting vs the normal word-centred input):**
- **E3, all boundary-trained models (−7.8 to −10.6 pp; −8.9 pp for the best recipe, Pilot B lr2):** these depend
  most on the true timestamps, and nearly all of it is the boundary vector, not the window.
  - Keeping the true boundary but placing the window at the clip centre costs only 1.5–3.0 pp.
  - Replacing the true boundary by the fixed mean span costs 8–12 pp.
  - **Feeding zeros collapses them to 5–12 %**: they never saw an all-zero boundary in training. A boundary model
    must never be run with zeros.
- **E2 (no boundary input):** −2.9 pp (79.07 → 76.13 with the full clip).
- **E3 trained with a zeroed boundary (boundary_off):** −3.0 pp (80.19 → 77.20 with the full clip).
- **The full clip is the better timestamp-free window** for every model: 0–4.4 pp above fixed_centre, never below it.

Without timestamps, all models land between 74 and 79 % (E2 76.1, boundary_off 77.2, E3 74.4–79.1). The seed-2
repeat alone moved E3's timestamp-free score from 77.8 to 75.6 (2.3 pp). **Without timestamps, no model is clearly
better than the others.** E3's 7 pp advantage exists only when the true word span is given.

**Full-run recipe (pending Pilot D for lr 1.2e-3, label smoothing, mixup and the speed flags):**
- E3: LRW boundary init + boundary input.
- lr 6e-4, dropout 0.2, weight decay 0.01, mixup 0.4.
- 1 warm-up epoch + cosine, batch 32, AMP, 30 epochs (every pilot curve was still rising), best-on-val selection.
- E2 and E1 stay as the comparison baselines at the same recipe.

**Which model for the app.** The benchmark model (E3 with CSV timestamps) is the wrong model for an app, because an
app has no word timestamps. Recommendations:
1. **Benchmark / paper number:** E3 with the true boundaries.
2. **App, with what exists today:** **E3 (lr 6e-4) on the full clip with the fixed mean span as its boundary**
   (77.8 / 79.1 % on the two seed-1 runs, 75.6 % at seed 2). It is the best measured timestamp-free setting and needs
   only one model. **E2 on the full clip (76.1 %)** is the simple fallback with no boundary input; it is within noise.
3. **Better app model (needs your OK; it is a training change):** train E3 with *boundary augmentation*. On a random
   share of training clips (e.g. 50 %), replace the true boundary with the fixed mean span or a jittered span. This
   teaches the model to cope with an approximate boundary. Test it as one 8-epoch pilot run on the 20 % subset,
   scored both with true boundaries and timestamp-free. If it keeps about 86 % with true boundaries and gains several
   points timestamp-free, it would serve both uses. A second option for the app is to estimate the word span at run
   time, e.g. from audio voice-activity detection, when audio is available.

### Update: boundary-augmentation pilot (C3, approved and run 2026-12-20)

C3 uses the same recipe as Pilot B lr2 (seed 1), plus boundary augmentation: on 50 % of training clips the boundary
is replaced by the fixed mean span or a ±0.1 s jittered span.

| val top-1 | Pilot B lr2 (seed 1) | C2 (seed 2) | **C3 (aug, seed 1)** | C3 − B lr2 |
|---|---|---|---|---|
| with timestamps (word-centred window, true boundary) | 86.76 | 86.17 | **85.48** | −1.28 |
| word-centred window + fixed span (boundary from no timestamps) | 76.56 | 74.59 | **81.95** | +5.39 |
| fully timestamp-free: full clip + fixed span | 77.84 | 75.55 | **79.34** | +1.50 |
| fully timestamp-free: clip-centre window + fixed span | 76.78 | 75.55 | **77.04** | +0.26 |
| all-zero boundary, full clip | 9.40 | 8.38 | 26.64 | (still unusable) |

What this shows:
- **The augmentation did its job for the boundary.** Given the fixed span inside the training-style word-centred
  window, C3 loses only 3.5 pp, against 10.2 pp before.
- **It buys little once the window is also timestamp-free.** In the realistic app case (full clip + fixed span), C3
  is +1.5 pp over the matched seed-1 run. That is inside the 2.3 pp seed spread seen on this metric, and level with
  C1 (79.12).
- **The remaining loss is window placement.** Training windows always have the word centred at frame 14.
  - With true boundaries, moving to the clip-centre window costs C3 4.3 pp, against 1.5–2.9 pp for the
    non-augmented E3 models.
  - With the fixed span, it costs C3 2.6 pp (full clip) to 4.9 pp (clip-centre window). The non-augmented models lose
    nothing there, but only because their fixed-span score is already low.
- **It costs about 1.3 pp with true timestamps** (85.48 vs 86.76). That is borderline: twice the rerun gap, but
  inside the binomial SE (about 1.1 pp per run).
- One seed only, so none of these C3 differences is established.

Updated recommendations:
- **Benchmark recipe: unchanged.** E3 without boundary augmentation, because it costs about 1 pp on the number we
  compare to 85.85.
- **App model:** E3 trained with boundary augmentation, run on the full clip with the fixed span, is the best measured
  timestamp-free setting (79.34). It only ties C1 (79.12), though. Picking the app model is not yet a clear decision.
- **Next step proposed (not run; needs approval):** add *temporal-shift augmentation* to C3. Shift the training window
  by a random ±3 frames with edge padding, so the word is not always at frame 14. That targets the window-placement
  loss C3 left behind. It is one more 8-epoch laptop run (about 10 min).
  - It needs either rolling the cached 29 frames (simple; loses up to 3 edge frames per clip) or a wider cache.
  - Ideally it is run with two seeds, to get past the 2.3 pp noise on this metric.

### Update: time-shift pilot (C4 = C3 + time shift ±3 frames, seeds 1 and 2; stop rule: > ~3 pp over C3)

| val top-1 | C3 (seed 1) | C4 seed 1 | C4 seed 2 | C4 mean | C4 mean − C3 |
|---|---|---|---|---|---|
| with timestamps | 85.48 | 86.01 | 85.37 | 85.69 | +0.21 |
| **no timestamps: full clip + fixed span (the decision measure)** | 79.34 | 81.21 | 80.78 | **81.00** | **+1.66** |
| no timestamps: clip-centre window + fixed span | 77.04 | 81.26 | 81.26 | 81.26 | +4.22 |
| word-centred window + fixed span | 81.95 | 81.37 | 81.53 | 81.45 | −0.50 |

**Decision under the agreed rule: stop.** On the decision measure C4 is +1.66 pp over C3, below the ~3 pp bar.
Temporal-shift augmentation is not adopted, and no further timestamp-free pilots are run.

Recorded for later, without changing the decision:
- The two C4 seeds agree closely (80.78 / 81.21).
- C4 removes the window-placement gap: all three windows give 81.2–81.5 with the fixed span.
- Its cost with true timestamps is negligible (85.69 mean vs 85.48 for C3; 86.76 / 86.17 without any augmentation).
- Against the non-augmented E3 recipe (77.84 / 75.55 on the decision measure), C4 is +4.3 pp on average.
- If the app model is revisited, C4's recipe (boundary aug p 0.5 + time shift ±3) is the best candidate measured:
  about 81 % with no timestamps.

