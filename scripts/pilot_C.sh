#!/usr/bin/env bash
# Pilot C (laptop): E3 (lrw_boundary init + boundary input), lr 6e-4, 8 epochs, official split, 20 % stratified
# train subset (subset_seed 0), full val, batch 32, AMP; val only. Resumable (finished runs skipped,
# interrupted ones continue from last.pt).
#   bash scripts/pilot_C.sh
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
C=configs/E3.yaml
P="--split official --subset 0.2 --subset_seed 0 --epochs 8 --runs_subdir pilot --eval_sets val --resume"
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
L="$RUNS/pilot/logs"; mkdir -p "$L"
run () {  # run <tag> <seed> [overrides...]
  local tag=$1 seed=$2; shift 2
  local rid="E3_lrw_boundary_official_s${seed}_${tag}"
  if [ -f "$RUNS/pilot/$rid/summary.json" ]; then echo "$rid: already finished, skipping"; return; fi
  local t0=$(date +%s)
  $PY -m src.train --config $C $P --tag $tag --set seed=$seed lr=6e-4 $EXTRA "$@" 2>&1 | tee "$L/$rid.log" \
    | grep --line-buffered -E "epoch [0-9]+/|subset|DIVERG|STOP|Error|resumed|val \("
  local rc=${PIPESTATUS[0]}
  echo "$rid exit=$rc sec=$(( $(date +%s)-t0 ))" | tee -a "$L/status.txt"
  if [ $rc -ne 0 ]; then echo "STOPPING: $rid failed (see $L/$rid.log)"; exit $rc; fi
}
run pilotC1_dropout0.1 1 dropout=0.1
run pilotC2_seed2      2 dropout=0.2
run pilotC3_baug0.5    1 dropout=0.2 "boundary_aug={p: 0.5, p_fixed: 0.5, jitter_sec: 0.1}"   # C27
BA="boundary_aug={p: 0.5, p_fixed: 0.5, jitter_sec: 0.1}"   # C28: C3 + temporal shift (+-3 frames, edge frames repeated)
run pilotC4_baug_tshift3 1 dropout=0.2 "$BA" aug.time_shift_max=3
run pilotC4_baug_tshift3 2 dropout=0.2 "$BA" aug.time_shift_max=3
