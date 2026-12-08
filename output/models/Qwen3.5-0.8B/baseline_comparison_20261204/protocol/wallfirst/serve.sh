#!/usr/bin/env bash
set -eu
sockets=$1
out=$2
device=$3
venv=/home/dex/.cache/easg-models/vllm-cu130
prior=$(cat /tmp/easg-nvfp4-current-dex)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$device" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_HOME="$venv/lib/python3.11/site-packages/nvidia/cu13" OMP_NUM_THREADS=2
export PATH="$venv/bin:$CUDA_HOME/bin:$prior/tools:$PATH"
export LIBRARY_PATH="$prior/libs:$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$prior/libs:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "$venv/bin/vllm" serve "$PWD/output/setup/Qwen3.5-0.8B" --served-model-name Qwen/Qwen3.5-0.8B --uds "$sockets/model.sock" --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.24 --max-model-len 196608 --kv-cache-memory-bytes 4608M --max-num-seqs 4 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":9,"video":0}' --skip-mm-profiling --generation-config vllm --reasoning-parser qwen3 --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' --seed 42 >"$out/vllm.log" 2>&1
