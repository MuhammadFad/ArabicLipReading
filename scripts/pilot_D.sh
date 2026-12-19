#!/usr/bin/env bash
# Pilot D (Colab T4): E3 init, boundary input on, official split, 50% stratified train subset (subset_seed 0),
# full val, 10 epochs, eval_every 1, val only. Resumable: finished runs (summary.json) are skipped, interrupted
# ones continue from last.pt. A run projected over 25 min stops itself (max_run_min) and this script stops.
#   EXTRA="num_workers=2" bash scripts/pilot_D.sh          # D1..D6, then TTA on D1's best.pt
#   bash scripts/pilot_D.sh tta                              # only the TTA evaluations
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
C=configs/E3.yaml
P="--split official --subset 0.5 --subset_seed 0 --epochs 10 --runs_subdir pilot --eval_sets val --resume"
COMMON="eval_every=1 max_run_min=25 delete_last_when_done=true"
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
L="$RUNS/pilot/logs"; mkdir -p "$L"
MIX=$($PY -c "from src.common import load_config; print(load_config('$C')['mixup_alpha'])")
MIXH=$($PY -c "print($MIX/2)")
run () {  # run <tag> <seed> [overrides...]
  local tag=$1 seed=$2; shift 2
  local rid="E3_lrw_boundary_official_s${seed}_${tag}"
  if [ -f "$RUNS/pilot/$rid/summary.json" ]; then echo "$rid: already finished, skipping"; return; fi
  local t0=$(date +%s)
  $PY -m src.train --config $C $P --tag $tag --set seed=$seed $COMMON $EXTRA "$@" 2>&1 | tee "$L/$rid.log" \
    | grep --line-buffered -E "epoch [0-9]+/|subset|DIVERG|STOP|TOO SLOW|Error|resumed|val \("
  local rc=${PIPESTATUS[0]} dt=$(( $(date +%s)-t0 ))
  echo "$rid exit=$rc sec=$dt" | tee -a "$L/status.txt"
  if [ $rc -ne 0 ]; then echo "STOPPING: $rid failed (see $L/$rid.log)"; exit $rc; fi
  if [ $dt -gt 1500 ]; then echo "STOPPING: $rid took $((dt/60)) min (> 25 min)"; exit 3; fi
}
if [ "$1" != "tta" ]; then
  run pilotD1_ref        1 lr=6e-4 dropout=0.2 weight_decay=0.01
  run pilotD2_lr1.2e-3   1 lr=1.2e-3 dropout=0.2 weight_decay=0.01
  run pilotD3_ls0.1      1 lr=6e-4 dropout=0.2 weight_decay=0.01 label_smoothing=0.1
  run pilotD4_mixup0     1 lr=6e-4 dropout=0.2 weight_decay=0.01 mixup_alpha=0
  run pilotD5_mixup$MIXH 1 lr=6e-4 dropout=0.2 weight_decay=0.01 mixup_alpha=$MIXH
  run pilotD6_ref_seed2  2 lr=6e-4 dropout=0.2 weight_decay=0.01
fi
D1="$RUNS/pilot/E3_lrw_boundary_official_s1_pilotD1_ref"
NW=$($PY -c "from src.common import load_config, parse_set; print(load_config('$C', parse_set('$EXTRA'.split()))['num_workers'])")
for m in none flip crops5 flip_crops5; do  # validation split only
  $PY -m src.evaluate --run_dir "$D1" --split val --ckpt best.pt --tta $m --num_workers $NW 2>&1 \
    | tee "$L/tta_$m.log" | grep -E '"top1"|"top5"|Error'
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "STOPPING: TTA $m failed (see $L/tta_$m.log)"; exit 1; }
done
$PY -m src.pilot_d_report
