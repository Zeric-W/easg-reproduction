set -eu
td=$1
base=$2
venv=/home/dex/.cache/easg-models/vllm-cu130
prior=$(cat /tmp/easg-nvfp4-current-dex)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_HOME="$venv/lib/python3.11/site-packages/nvidia/cu13" OMP_NUM_THREADS=2
export PATH="$venv/bin:$CUDA_HOME/bin:$prior/tools:$PATH"
export LIBRARY_PATH="$prior/libs:$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$prior/libs:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "$venv/bin/vllm" serve "$PWD/output/setup/Qwen3.5-0.8B" --served-model-name Qwen/Qwen3.5-0.8B --uds "$td/model.sock" --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.29 --max-model-len 24576 --kv-cache-memory-bytes 1850M --max-num-seqs 4 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":9,"video":0}' --skip-mm-profiling --generation-config vllm --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' --seed 42 >"$base/vllm.log" 2>&1
