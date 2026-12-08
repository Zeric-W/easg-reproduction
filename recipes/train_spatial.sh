#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'Usage: train_spatial.sh {frame|tcp} PREPARED_ROOT LOCAL_BASE_MODEL NEW_OUTPUT_DIR' >&2
  exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "$1" in
  frame) project="$root/libero-finetune" ;;
  tcp) project="$root/libero-finetune-easg" ;;
  *) echo "Unknown branch: $1" >&2; exit 2 ;;
esac
export DATA_ROOT="$(realpath "$2")/$1" MODEL_PATH="$(realpath "$3")" OUTPUT_DIR="$(realpath -m "$4")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" NUM_GPUS=4
export SUITE=libero_spatial RECIPE=libero_spatial WRIST_VIEW=raw
export NUM_TRAIN_EPOCHS=70 MAX_STEPS=-1 PER_DEVICE_TRAIN_BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=2
export ANSWER_ONLY_LOGITS=true CHANNELS_LAST_VISION_PATCHES=true
export LOGGING_STEPS=5 SAVE_STEPS=100 SAVE_TOTAL_LIMIT=2 DATALOADER_NUM_WORKERS=3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
if [[ -d "$OUTPUT_DIR" && -n "$(ls -A "$OUTPUT_DIR")" && -z "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  echo 'Use a fresh output directory or set RESUME_FROM_CHECKPOINT to the exact local checkpoint.' >&2; exit 2
fi
cd "$project"
exec bash scripts/train.sh
