# Pilot D: E3 (LRW video+boundary init, boundary on), official split, 50% train subset

Every number below is read from `runs/pilot/` (train_log.csv, summary.json, eval_val_*/metrics.json,
speedtest/*.json). Validation split only; the test split was not evaluated.

Train subset: 7500 clips (stratified 50%, subset_seed 0). Val: 1873 clips. 10 epochs, eval every 1 epoch(s), batch 32, AMP.

## Runs

| run | change vs D1 | seed | status | best val top-1 (epoch) | val top-5 @best | final val top-1 | Δ best vs D1 | inside seed noise? | still rising (last 3) | s/epoch | min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pilotD1_ref | reference: lr 6e-4, dropout 0.2, wd 0.01 | 1 | done | 0.9295 (9) | 0.9915 | 0.9194 | +0.00 pp | — | yes | 98 | 16.3 |
| pilotD2_lr1.2e-3 | lr 1.2e-3 | 1 | done | 0.9274 (9) | 0.9915 | 0.9247 | -0.21 pp | yes* | yes | 97 | 16.2 |
| pilotD3_ls0.1 | label smoothing 0.1 | 1 | done | 0.9349 (9) | 0.9909 | 0.9290 | +0.53 pp | yes* | yes | 99 | 16.4 |
| pilotD4_mixup0 | mixup off (alpha 0) | 1 | done | 0.9258 (8) | 0.9915 | 0.9242 | -0.37 pp | yes* | yes | 99 | 16.5 |
| pilotD5_mixup0.2 | mixup alpha 0.2 (half) | 1 | done | 0.9269 (9) | 0.9883 | 0.9258 | -0.27 pp | yes* | yes | 100 | 16.7 |
| pilotD6_ref_seed2 | reference, seed 2 | 2 | partial (3 ep) | 0.8526 (3) | 0.9754 | 0.8526 |  | — | no | 98 | 4.9 |

## Seed noise

- **D6 (D1 with seed 2) is not usable: partial (3 ep).** It stopped when the Colab runtime quota ran out; Drive kept only the epochs listed in its train_log.csv (and last.pt from an earlier epoch). It is not used for any comparison.
- Fallback yardstick (approximate; marked * in the table): the Pilot C rerun noise, pilotB_lr2 (seed 1, Colab T4) vs pilotC2_seed2 (seed 2, laptop), 20% subset: |Δ best| = **0.59 pp**. Different subset size and hardware, so it is a rough scale, not a measured noise level for this setup.
- for scale: binomial SE of a difference of two accuracies at p=0.930, n=1873: 0.84 pp (2 SE = 1.67 pp)

## Test-time augmentation (D1 best.pt, val)

| TTA | views | val top-1 | gain vs none | val top-5 | macro-F1 |
|---|---|---|---|---|---|
| none | 1 | 0.9295 | +0.00 pp | 0.9915 | 0.9288 |
| flip | 2 | 0.9285 | -0.11 pp | 0.9909 | 0.9278 |
| crops5 | 5 | 0.9317 | +0.21 pp | 0.9915 | 0.9309 |
| flip_crops5 | 10 | 0.9327 | +0.32 pp | 0.9920 | 0.9320 |

(checkpoint epoch 9; n = 1873.) TTA gains are on the same checkpoint, so seed noise does not apply; the binomial SE above is an upper bound on their noise (paired samples).

## Speed test (E3, batch 32, 3000-clip train subset, 100 timed steps after 10 warm-up steps, 2 workers)

| variant | channels_last | cudnn_benchmark | s/step | speed-up | GPU util mean / max (%) | peak alloc (GB) | peak reserved (GB) |
|---|---|---|---|---|---|---|---|
| baseline | False | False | 0.435 | ×1.00 | 90 / 100 | 4.15 | 5.28 |
| channels_last | True | False | 0.328 | ×1.33 | 88 / 100 | 4.10 | 4.65 |
| cudnn_benchmark | False | True | 0.369 | ×1.18 | 87 / 100 | 12.00 | 12.22 |
| both | True | True | 0.317 | ×1.37 | 86 / 100 | 12.00 | 12.23 |

GPU: Tesla T4

Accuracy check (2 epochs, same subset, val):

| variant | seed | val top-1 at the last epoch | val top-5 | s/epoch |
|---|---|---|---|---|
| baseline | 1 | 0.6060 | 0.8895 | 51 |
| both | 1 | 0.6044 | 0.8900 | 46 |
| baseline | 2 | 0.5675 | 0.8857 | 54 |

![val curves](pilot_D_val_curves.png)

## Recommendation for the full-run recipe

**Status.** D1–D5 finished (10/10 epochs each, 18–20 min wall time per run on the T4, no divergence). D6 (the seed-noise
replicate of D1) stopped at epoch 3 when the Colab runtime quota ran out; Drive had kept only epochs 1–3 of its log
(last.pt from epoch 2). We decided not to finish it on the laptop: up to epoch 3 it followed D1 (85.26 vs 85.42), one
extra seed gives only a rough noise figure, and finishing it would mix two GPUs and need a looser time limit. Pilot D
is therefore closed **without a measured seed-noise figure at the 50 % subset**. The Pilot C rerun gap (0.59 pp, 20 %
subset) is used as an approximate yardstick.

**What the runs show (best val top-1, n = 1873; 1 pp ≈ 19 clips).**
- All five runs land within 0.9 pp (92.58–93.49), and every difference from D1 is within the approximate 0.59 pp
  yardstick or just at its edge, and well inside the binomial 2 SE (1.67 pp; an overstatement for paired runs on one
  val set, but it gives the scale). No change is a clear win or a clear loss.
- **lr 1.2e-3 (D2): 92.74, −0.21 pp.** Slower in the early epochs (81.47 vs 85.42 at epoch 3) and level by the end. Keep 6e-4.
- **Label smoothing 0.1 (D3): 93.49, +0.53 pp, the best run.** Also best macro-F1 (93.41 vs 92.88) and ahead of D1 at
  every epoch (1–10). The gain is about 10 clips, at the edge of noise: likely helpful, not proven. It costs nothing.
- **Mixup off (D4): 92.58, −0.37 pp.** It fits the training set far more closely (train top-1 93.4 vs 73.6 at the end) and
  peaks earlier (epoch 8). **Mixup 0.2 (D5): 92.69, −0.27 pp.** Neither beats 0.4; a 30-epoch run will overfit more,
  which favours keeping mixup on. Keep 0.4.
- **TTA on D1's best.pt.** `none` reproduces D1's own val score exactly (92.95, sanity check passed). flip −0.11 pp,
  crops5 +0.21 pp, flip_crops5 +0.32 pp (6 clips, 10× the eval cost). These are paired comparisons on one checkpoint,
  so they are less noisy than seed noise, but the gains are small. Optional at reporting time; if used, it must be
  chosen on val and reported separately from the single-view number.
- **Speed flags.** On the T4, channels_last + cudnn_benchmark give 0.317 vs 0.435 s/step (×1.37) with no accuracy
  cost at 2 epochs (60.44 vs 60.60, while the two baseline seeds differed by 3.85 pp). GPU util was 86–90 % (above the
  60 % stop line). They are already on in `configs/base.yaml` (the old behaviour), so nothing changes. On the laptop
  RTX 4060, channels_last was slower in a 5-step smoke test, so laptop runs could turn it off (`--set channels_last=false`),
  but that was a smoke test, not a measurement.

**Recommended full-run recipe (benchmark model).** E3 (LRW video+boundary init, boundary input on), official split,
full train set, lr 6e-4, dropout 0.2, weight decay 0.01, mixup 0.4, **label smoothing 0.1** (the only change from the
Pilot C recipe), 30 epochs, select best on val, channels_last + cudnn_benchmark on (Colab). Evaluate the test split
once, with the val-selected checkpoint, after the recipe is fixed. Run at least two seeds of the final recipe so the
report has a real noise figure. Pilot D could not provide one.

**Caveats.** 10-epoch pilot with a short warm-up on a 50 % subset; most runs peaked at epoch 9 of 10. The relative
order of sub-1-pp options may not carry over to 30 epochs on the full set.

