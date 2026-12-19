#!/usr/bin/env bash
# Full experiment plan (NOT run yet). Each line is resumable: re-run the same line with --resume after an
# interruption (src.cv / src.sweep skip finished folds/runs; add --resume to continue a half-finished one).
# Run from the project root with the lrwar env active.  Projected laptop times: see Phase-0 report.
set -e
PY="python -u -X utf8"
$PY -m src.data.build_cache                        # once (already built on this laptop: C:\lrwar\cache)

for S in official speaker; do
  $PY -m src.train   --config configs/E1.yaml --split $S          # E1 random init
  $PY -m src.train   --config configs/E2.yaml --split $S          # E2 LRW video init
  $PY -m src.train   --config configs/E3.yaml --split $S          # E3 LRW boundary init + boundaries
  $PY -m src.teacher --config configs/E4.yaml --split $S          # E4 audio teacher + logits
  $PY -m src.train   --config configs/E5.yaml --split $S          # E5 = E3 + KD from E4
done
# optional E6 (official split)
$PY -m src.train --config configs/E6_a03.yaml --split official
$PY -m src.train --config configs/E6_a07.yaml --split official

$PY -m src.sweep                                                  # OFAT sweep, 7 runs x 8 epochs
for C in E1 E2 E3; do $PY -m src.cv --config configs/$C.yaml; done        # 5-fold x 12 epochs
$PY -m src.cv --config configs/E2.yaml --group_by speaker                  # speaker-grouped CV
$PY -m src.report_plots
