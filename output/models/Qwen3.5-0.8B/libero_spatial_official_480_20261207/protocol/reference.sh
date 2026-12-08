#!/bin/bash
set -eu
r=$1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "$PWD/output/.libero-sim/bin/python" "$r/protocol/reference.py" --benchmark libero_spatial --model-path "$PWD/output/setup/Qwen3.5-0.8B" --adapter-path "$r/adapter" --model-python "$r/protocol/model-python" --libero-root "$PWD/output/setup/LIBERO-pinned" --prompt-template "$r/protocol/official/prompt.txt" --device cuda:5 --render-gpu-device-id 5 --episodes-per-task 1 --seed 7 > "$r/verification/official_hf.log" 2>&1
