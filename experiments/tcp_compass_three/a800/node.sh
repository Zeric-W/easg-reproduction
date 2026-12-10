#!/usr/bin/env bash
set -euo pipefail
cd /data/wujingyi/easg-c3-20261208
source suite/recipes/libero_spatial.sh
rank=$1
resume=${2:-}
export PYTHONPATH="$PWD/overlay" PATH="$PWD/runtime/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/runtime/lib:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
# Only LoRA gradients cross the inter-node link. Use the cluster's TCP network for this run.
export NCCL_IB_DISABLE=1
args=(suite/scripts/finetune.py --model-path "$PWD/base" --train-file "$PWD/data/tcp/samples.jsonl" --image-root "$PWD/data/tcp"
      --output-dir "$PWD/training" --wrist-view tcp-compass-three --num-train-epochs 70 --max-steps -1
      --per-device-train-batch-size 8 --gradient-accumulation-steps 1 --max-seq-length 8192
      --learning-rate 5e-5 --warmup-ratio 0.04 --weight-decay 0 --lr-scheduler-type cosine --max-grad-norm 1
      --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --target-modules "$TARGET_MODULES"
      --ce-weight 5 --gripper-ce-weight 5 --sign-format-weight 1 --digit-format-weight 1
      --bf16 --attn-implementation sdpa --optim adamw_torch --no-gradient-checkpointing
      --channels-last-vision-patches --answer-only-logits --logging-steps 10 --save-steps 250
      --save-total-limit 2 --dataloader-num-workers 4 --seed 42)
if [[ -n "$resume" ]]; then args+=(--resume-from-checkpoint "$resume"); fi
exec runtime/bin/python -m torch.distributed.run --nnodes 2 --nproc-per-node 8 --node-rank "$rank" \
    --master-addr "${EASG_MASTER_ADDR:-easg-a800-primary}" --master-port 29749 "${args[@]}"
