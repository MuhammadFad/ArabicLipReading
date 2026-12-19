#!/usr/bin/env bash
# Pilot study (official split, 20% stratified train subset, val only). Resumable: re-running skips finished
# runs (summary.json present) and continues interrupted ones from last.pt.
#   bash scripts/pilot.sh A              # Pilot A: E1, E2, E3 x 10 epochs
#   bash scripts/pilot.sh B E3           # Pilot B on E3 (or E2) x 8 epochs, one change at a time
# Extra overrides for every run (e.g. on Colab):  EXTRA="num_workers=2 delete_last_when_done=true" bash scripts/pilot.sh A
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
P="--split official --subset 0.2 --subset_seed 0 --runs_subdir pilot --eval_sets val --resume"
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
L="$RUNS/pilot/logs"; mkdir -p "$L"
run () {  # run <label> <config> <epochs> <tag> [overrides...]
  local n=$1 cfg=$2 ep=$3 tag=$4; shift 4
  local name=$($PY -c "from src.common import load_config; print(load_config('$cfg')['name'])")
  if [ -f "$RUNS/pilot/${name}_official_s1_${tag}/summary.json" ]; then echo "$n: already finished, skipping"; return; fi
  local t0=$(date +%s)
  $PY -m src.train --config $cfg $P --epochs $ep --tag $tag --set $EXTRA "$@" 2>&1 | tee "$L/$n.log" | grep --line-buffered -E "epoch [0-9]+/|subset|DIVERG|STOP|Error|resumed"
  local rc=${PIPESTATUS[0]}
  echo "$n exit=$rc sec=$(( $(date +%s)-t0 ))" | tee -a "$L/status.txt"
  if [ $rc -ne 0 ]; then echo "STOPPING: $n failed (see $L/$n.log)"; exit $rc; fi
}
if [ "$1" = "A" ]; then
  run A_E1 configs/E1.yaml 10 pilotA
  run A_E2 configs/E2.yaml 10 pilotA
  run A_E3 configs/E3.yaml 10 pilotA
elif [ "$1" = "B" ]; then
  B=$2; C=configs/$B.yaml
  LR=$($PY -c "from src.common import load_config; print(load_config('$C')['lr'])")
  WD=$($PY -c "from src.common import load_config; print(load_config('$C')['weight_decay'])")
  DO=$($PY -c "from src.common import load_config; print(load_config('$C')['dropout'])")
  lr05=$($PY -c "print($LR*0.5)"); lr2=$($PY -c "print($LR*2)"); wd2=$($PY -c "print($WD*2)"); do1=$($PY -c "print(round($DO+0.1,4))")
  run B_${B}_base   $C 8 pilotB_base
  run B_${B}_lr0.5  $C 8 pilotB_lr0.5   lr=$lr05
  run B_${B}_lr2    $C 8 pilotB_lr2     lr=$lr2
  run B_${B}_drop+0.1 $C 8 pilotB_dropout+0.1 dropout=$do1
  run B_${B}_wd2    $C 8 pilotB_wd2     weight_decay=$wd2
  if [ "$B" = "E3" ]; then  # boundary OFF: same model/checkpoint, boundary channel fed zeros
    run B_${B}_boundary_off $C 8 pilotB_boundary_off zero_boundary=true
  else                      # boundary ON: LRW video init + zero-initialised boundary input channel
    run B_${B}_boundary_on  $C 8 pilotB_boundary_on use_boundary=true
  fi
else
  echo "usage: bash scripts/pilot.sh A | B <E2|E3>"; exit 1
fi
