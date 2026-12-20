#!/usr/bin/env bash
# 5-fold stratified CV of the C4 recipe (configs/E3_c4aug_full.yaml) over official train+val, 12 epochs per fold,
# last-epoch model scored on the held-out fold, test untouched. Folds are deterministic (seed 1), so they can be
# split across machines:   FOLD_IDS=0,1 bash scripts/cv_c4aug.sh     (account A)
#                          FOLD_IDS=2,3,4 bash scripts/cv_c4aug.sh   (account B)
# then copy all fold folders into one runs_root and:   bash scripts/cv_c4aug.sh summarize
# Re-run the same line after a disconnect: finished folds are skipped, an interrupted fold resumes from last.pt.
set -e -o pipefail
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
C="--config configs/E3_c4aug_full.yaml --val_every 1 --resume"
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
L="$RUNS/logs"; mkdir -p "$L"
if [ "${1:-train}" = summarize ]; then
  $PY -m src.cv $C --summarize
else
  $PY -m src.cv $C ${FOLD_IDS:+--fold_ids $FOLD_IDS} 2>&1 | tee -a "$L/cv_E3_lrw_boundary_strat_k5.log"
fi
