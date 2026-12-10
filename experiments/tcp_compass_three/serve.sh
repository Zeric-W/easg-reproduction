set -eu
run=$1
td=$2
gpu=$3
tag=$4
venv=/home/dex/.cache/easg-models/vllm-cu130
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_HOME="$venv/lib/python3.11/site-packages/nvidia/cu13" OMP_NUM_THREADS=3
mkdir -p "$td/lib"
ln -sfn "$CUDA_HOME/lib/libcudart.so.13" "$td/lib/libcudart.so"
export PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$td/lib:$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$td/lib:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "$venv/bin/vllm" serve "${EASG_MERGED_MODEL:-$run/merged}" --served-model-name "${EASG_POLICY_MODEL:-Qwen3.5-0.8B-tcp-step136220}" --uds "$td/$tag.sock" --dtype bfloat16 --gpu-memory-utilization 0.24 --max-model-len 16384 --kv-cache-memory-bytes 1850M --max-num-seqs 32 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":9,"video":0}' --skip-mm-profiling --generation-config vllm --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32]}' --seed 42 >"$run/$tag.log" 2>&1
