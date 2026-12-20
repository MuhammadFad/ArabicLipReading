#!/usr/bin/env bash
# Full E1: official split, 30 epochs, val only. Re-run after a disconnect to continue from last.pt.
#   bash scripts/E1_full.sh           # train / resume, then report
#   bash scripts/E1_full.sh report    # rebuild the report from a finished run
set -e -o pipefail
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
C=configs/E1_full.yaml
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
rid=$($PY -c "from src.common import load_config; from src.train import run_id_for; print(run_id_for(load_config('$C'), 'full'))")
L="$RUNS/logs"; mkdir -p "$L"

if [ "${1:-train}" = train ]; then
  if [ -f "$RUNS/$rid/summary.json" ]; then
    echo "$rid: summary.json present, skipping training"
  else
    $PY -m src.e1_full_check --config "$C" --prepare
    t0=$(date +%s)
    # Keep the earlier log too if this is a resume.
    set +e
    $PY -m src.train --config "$C" --split official --eval_sets val --tag full --resume 2>&1 | tee -a "$L/$rid.log"
    rc=$?
    set -e
    echo "$rid exit=$rc sec=$(( $(date +%s)-t0 ))" | tee -a "$L/status.txt"
    if [ "$rc" -ne 0 ]; then echo "STOPPING: see $L/$rid.log"; exit "$rc"; fi
  fi
elif [ "$1" != report ]; then
  echo "usage: bash scripts/E1_full.sh [train|report]" >&2; exit 2
fi
$PY -m src.e1_full_report --run_dir "$RUNS/$rid"
