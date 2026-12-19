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
