#!/usr/bin/env bash
# Full E3: official split, 30 epochs, val only, Pilot D3 recipe. Re-run after a disconnect to continue from last.pt.
#   SEED=1 bash scripts/E3_full.sh           # train / resume, then report   (SEED defaults to 1)
#   SEED=1 bash scripts/E3_full.sh report    # rebuild the report from a finished run
set -e -o pipefail
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
C=configs/E3_full.yaml
SEED=${SEED:-1}
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
rid=$($PY -c "from src.e3_full_check import load; from src.train import run_id_for; print(run_id_for(load('$C', $SEED), 'full'))")
L="$RUNS/logs"; mkdir -p "$L"

if [ "${1:-train}" = train ]; then
  if [ -f "$RUNS/$rid/summary.json" ]; then
    echo "$rid: summary.json present, skipping training"
  else
    $PY -m src.e3_full_check --config "$C" --seed "$SEED" --prepare
    t0=$(date +%s)
    # Keep the earlier log too if this is a resume.
    set +e
    $PY -m src.train --config "$C" --split official --eval_sets val --tag full --resume --set seed=$SEED 2>&1 \
      | tee -a "$L/$rid.log"
    rc=$?
    set -e
    echo "$rid exit=$rc sec=$(( $(date +%s)-t0 ))" | tee -a "$L/status.txt"
    if [ "$rc" -ne 0 ]; then echo "STOPPING: see $L/$rid.log"; exit "$rc"; fi
  fi
elif [ "$1" != report ]; then
  echo "usage: SEED=1 bash scripts/E3_full.sh [train|report]" >&2; exit 2
fi
$PY -m src.e3_full_report --run_dir "$RUNS/$rid"
