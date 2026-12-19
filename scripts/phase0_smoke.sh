#!/usr/bin/env bash
# Phase-0 smoke tests: every code path end to end on small subsets (1 epoch). Logs -> runs/phase0_smoke/
# Run from the project root in Git Bash (or any bash) with the lrwar env on PATH.
cd "$(dirname "$0")/.."
L=runs/phase0_smoke; mkdir -p $L
PY="python -u -X utf8"
: > $L/status.txt
run () {  # name, command...
  local n=$1; shift
  local t0=$(date +%s)
  "$@" > $L/$n.log 2>&1
  local rc=$?
  echo "$n exit=$rc sec=$(( $(date +%s) - t0 ))" | tee -a $L/status.txt
}
S="--smoke_n 1000 --epochs 1 --tag smoke --overwrite"
run E1_smoke $PY -m src.train --config configs/E1.yaml $S
run E2_smoke $PY -m src.train --config configs/E2.yaml $S
run E3_smoke $PY -m src.train --config configs/E3.yaml $S
run E5_dummy_smoke $PY -m src.train --config configs/E5.yaml $S --dummy_teacher --tag smoke_dummy
run E4_teacher_smoke $PY -m src.teacher --config configs/E4.yaml --split official --subset 1000 --epochs 1 --tag smoke --overwrite
run E5_realteacher_smoke $PY -m src.train --config configs/E5.yaml $S --tag smoke_realteacher \
    --set 'distill.teacher_logits={runs_root}/E4_audio_teacher_{split}_s{teacher_seed}_smoke/teacher_logits.npy'
run E4_crossfit_smoke $PY -m src.teacher --config configs/E4.yaml --split official --subset 1000 --epochs 1 --tag smoke --crossfit --overwrite
run E2_speaker_smoke $PY -m src.train --config configs/E2.yaml --split speaker $S
run evaluate_cli $PY -m src.evaluate --run_dir runs/E2_lrw_video_official_s1_smoke --split test --ckpt best.pt
# resume: 2 epochs total; first 1 epoch, then --resume to epoch 2
run resume_part1 $PY -m src.train --config configs/E2.yaml --smoke_n 300 --epochs 1 --tag smoke_resume --overwrite
run resume_part2 $PY -m src.train --config configs/E2.yaml --smoke_n 300 --epochs 2 --tag smoke_resume --resume
run cv_2fold_smoke $PY -m src.cv --config configs/E2.yaml --folds 2 --epochs 1 --subset 600
run cv_2fold_speaker_smoke $PY -m src.cv --config configs/E2.yaml --folds 2 --epochs 1 --subset 600 --group_by speaker
run sweep_smoke $PY -m src.sweep --epochs 1 --subset 300 --only default optimizer=sgd
run report_smoke $PY -m src.report_plots --include_smoke
run unit_tests $PY -m unittest tests.test_boundaries tests.test_windowing tests.test_losses
