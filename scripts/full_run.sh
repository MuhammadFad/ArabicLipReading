#!/usr/bin/env bash
# Full runs E2, E3_c4aug, E4 (audio teacher), E5 (KD), E5b (C4 + KD) and E2_c28: official split, 30 epochs, val only.
# E3_c4aug_spk: speaker-independent split (split_speaker_independent.csv); after training it also scores the three
# val conditions (src.eval_test --split val; needs cache_eval/speaker_val) before the report.
# E5b / E2_c28 train through src.guarded_train: stop (exit 3) if best val top-1 < 20 % after epoch 8.
# Re-run after a disconnect to continue from last.pt (src.full_check --prepare refuses an inconsistent resume).
#   SEED=1 bash scripts/full_run.sh E2            # train / resume, then report   (SEED defaults to 1)
#   SEED=1 bash scripts/full_run.sh E2 report     # rebuild the report from a finished run
# E5 needs E4 (seed 1) finished first: it reads runs/E4_audio_teacher_official_s1_full/teacher_logits.npy.
set -e -o pipefail
cd "$(dirname "$0")/.."
PY="python -u -X utf8"
EXP=${1:?usage: SEED=1 bash scripts/full_run.sh E2|E3_c4aug|E4|E5|E5b|E2_c28|E3_c4aug_spk [train|report]}
MODE=${2:-train}
SEED=${SEED:-1}
C=$($PY -c "from src.full_check import EXPS; print(EXPS['$EXP']['config'])")
TAG=$($PY -c "from src.full_check import EXPS; print(EXPS['$EXP']['tag'])")
SPLIT=$($PY -c "from src.full_check import split_of; print(split_of('$EXP'))")
TRAIN=$($PY -c "from src.full_check import EXPS; print('src.guarded_train' if EXPS['$EXP'].get('guard') else 'src.train')")
RUNS=$($PY -c "from src.common import load_paths; print(load_paths()['runs_root'])")
rid=$($PY -m src.full_check --exp "$EXP" --seed "$SEED" --run_id)
L="$RUNS/logs"; mkdir -p "$L"

if [ "$MODE" = train ]; then
  done_file="$RUNS/$rid/summary.json"; [ "$EXP" = E4 ] && done_file="$RUNS/$rid/teacher_logits.npy"
  if [ -f "$RUNS/$rid/DIVERGED.txt" ]; then
    echo "STOPPING: $rid diverged earlier ($(cat "$RUNS/$rid/DIVERGED.txt")). Not restarting."; exit 3
  fi
  if [ -f "$done_file" ]; then
    echo "$rid: $(basename "$done_file") present, skipping training"
  else
    $PY -m src.full_check --exp "$EXP" --seed "$SEED" --prepare
    t0=$(date +%s)
    # Keep the earlier log too if this is a resume.
    set +e
    if [ "$EXP" = E4 ]; then  # trains on all train clips, then writes teacher logits for them
      $PY -m src.teacher --config "$C" --split official --tag "$TAG" --resume --set seed=$SEED 2>&1 | tee -a "$L/$rid.log"
    else
      $PY -m $TRAIN --config "$C" --split "$SPLIT" --eval_sets val --tag "$TAG" --resume --set seed=$SEED 2>&1 \
        | tee -a "$L/$rid.log"
    fi
    rc=$?
    set -e
    echo "$rid exit=$rc sec=$(( $(date +%s)-t0 ))" | tee -a "$L/status.txt"
    if [ "$rc" -ne 0 ]; then echo "STOPPING: see $L/$rid.log"; exit "$rc"; fi
  fi
elif [ "$MODE" != report ]; then
  echo "usage: SEED=1 bash scripts/full_run.sh E2|E3_c4aug|E4|E5|E5b|E2_c28|E3_c4aug_spk [train|report]" >&2; exit 2
fi
if [ "$SPLIT" = speaker ] && [ ! -f "$RUNS/$rid/eval_val_best_no_timestamps/metrics.json" ]; then
  # three val conditions on best.pt (true boundary / average span / full clip + average span); never test
  $PY -m src.eval_test --split val --run_dirs "$RUNS/$rid" 2>&1 | tee -a "$L/$rid.log"
fi
$PY -m src.full_report --exp "$EXP" --run_dir "$RUNS/$rid"
