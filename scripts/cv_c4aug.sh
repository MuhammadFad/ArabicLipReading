#!/usr/bin/env bash
# 5-fold CV of the C4 recipe (configs/E3_c4aug_full.yaml: E3 init + boundary input, C27 + C28, seed 1) over official
# TRAIN+VAL only (test held out), 12 epochs per fold (configs/cv.yaml). Folds = whole speaker clusters, balanced per
# word (--group_by speaker_balanced). best.pt per fold chosen on the fold's own held-out part (kept); C27 span and the
# average-span conditions use the mean span of the fold's TRAIN rows. Each fold is scored in three conditions (true
# boundary / average span / full clip + average span); needs cache_eval/official_trainval (src.data.build_cv_windows).
#   bash scripts/cv_c4aug.sh smoke       # fold 0, 1 epoch, 10 % of the pool; smoke folders deleted on success
#   bash scripts/cv_c4aug.sh             # all folds (or FOLD_IDS=0,1 for some; deterministic, can be split
#                                        # across accounts), then the summary once all 5 are in this runs/
#   bash scripts/cv_c4aug.sh summarize   # cv_summary.csv/json, cv_folds_bar.png, cv_plot.png, pooled_<cond>/
# Re-run the same line after a disconnect: finished folds are skipped, an interrupted fold resumes from last.pt, a fold
# trained but not yet scored is only scored.
set -e -o pipefail
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
C="--config configs/E3_c4aug_full.yaml --set name=E3_c4aug --group_by speaker_balanced --select best --keep_best
   --fold_span --conditions --val_every 1 --resume"
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
L="$RUNS/logs"; mkdir -p "$L"
NAME=cv_E3_c4aug_spkbal_k5
case "${1:-train}" in
  smoke)
    $PY -m src.cv $C --fold_ids 0 --epochs 1 --subset_frac 0.1 2>&1 | tee -a "$L/${NAME}_smoke.log"
    echo "smoke OK: deleting the smoke folders"; rm -rf "$RUNS/${NAME}_subf0.1" "$RUNS/${NAME}_subf0.1_official_s1_f0" ;;
  summarize)
    $PY -m src.cv $C --summarize ;;
  train)
    $PY -m src.cv $C ${FOLD_IDS:+--fold_ids $FOLD_IDS} 2>&1 | tee -a "$L/$NAME.log" ;;
  *) echo "usage: [FOLD_IDS=0,1] bash scripts/cv_c4aug.sh [smoke|train|summarize]" >&2; exit 2 ;;
esac
