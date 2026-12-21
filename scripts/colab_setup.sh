#!/usr/bin/env bash
# Colab runtime setup. Run from the repo root after mounting Drive:
#   DRIVE=/content/drive/MyDrive/LRWAR_colab bash scripts/colab_setup.sh
# 1) copies the cache (and processed/ if it is on Drive) to the runtime's local disk: training reads local files,
#    memmap reads from the Drive mount would be slow; 2) clones Ma et al.'s model code into third_party/ if missing;
# 3) installs requirements-colab.txt; 4) prints nvidia-smi. runs/ (incl. last.pt / best.pt) and reports/ are
# written to Drive through configs/paths.colab.yaml (export LRWAR_PATHS=configs/paths.colab.yaml).
set -e
cd "$(dirname "$0")/.."
DRIVE=${DRIVE:-/content/drive/MyDrive/LRWAR_colab}
[ -d "$DRIVE" ] || { echo "Drive folder $DRIVE not found: mount Drive first"; exit 1; }
mkdir -p /content/cache
for f in frames.npy boundary.npy index.csv cache_info.json sorted_labels.txt audio.npy; do
  if [ -f "$DRIVE/cache/$f" ]; then
    if [ -f "/content/cache/$f" ] && [ "$(stat -c %s "/content/cache/$f")" = "$(stat -c %s "$DRIVE/cache/$f")" ]; then
      echo "cache/$f already local"
    else
      t0=$(date +%s); cp "$DRIVE/cache/$f" /content/cache/; echo "copied cache/$f in $(( $(date +%s)-t0 )) s"
    fi
  elif [ "$f" != "audio.npy" ]; then echo "MISSING $DRIVE/cache/$f"; exit 1; fi
done
# Optional eval windows (src.eval_test / src.cv): EVAL_WINDOWS="speaker_val official_trainval" copies those
# folders from $DRIVE/cache_eval/ to /content/cache_eval/ (paths.colab.yaml: cache_root/../cache_eval). Default: none.
for w in ${EVAL_WINDOWS:-}; do
  [ -f "$DRIVE/cache_eval/$w/info.json" ] || { echo "MISSING $DRIVE/cache_eval/$w (upload it from C:/lrwar/cache_eval/$w)"; exit 1; }
  if [ -f "/content/cache_eval/$w/info.json" ] && [ "$(du -sb "/content/cache_eval/$w" | cut -f1)" = "$(du -sb "$DRIVE/cache_eval/$w" | cut -f1)" ]; then
    echo "cache_eval/$w already local"
  else
    t0=$(date +%s); mkdir -p /content/cache_eval; rm -rf "/content/cache_eval/$w"
    cp -r "$DRIVE/cache_eval/$w" /content/cache_eval/; echo "copied cache_eval/$w in $(( $(date +%s)-t0 )) s"
  fi
done
if [ -d "$DRIVE/processed" ] && [ ! -d /content/processed ]; then
  t0=$(date +%s); cp -r "$DRIVE/processed" /content/processed; echo "copied processed/ in $(( $(date +%s)-t0 )) s"
fi
ls "$DRIVE/checkpoints"/*.pth >/dev/null || { echo "MISSING $DRIVE/checkpoints/*.pth"; exit 1; }
T=third_party/Lipreading_using_Temporal_Convolutional_Networks
[ -d "$T" ] || { mkdir -p third_party; git clone -q https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks "$T"; }
pip -q install -r requirements-colab.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi
df -h /content | tail -1
