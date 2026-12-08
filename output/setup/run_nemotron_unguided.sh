#!/usr/bin/env bash
set -euo pipefail

easg_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$easg_root"
easg_run=output/models/nvidia@nemotron-3.5-super-vl+free/pick_place_banana/unguided
exec >>output/setup/pick_place_banana_nemotron_unguided.log 2>&1
if [[ -e "$easg_run" ]]; then
    printf 'Output already exists: %s\n' "$easg_run" >&2
    exit 1
fi

easg_gpu=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
    sort -t, -k2,2nr -k3,3n |
    awk -F, 'NR == 1 { print $1 }')
printf 'Starting unguided EASG trial on GPU %s at %s\n' "$easg_gpu" "$(date -u +%FT%TZ)"

export OPENROUTER_API_KEY
OPENROUTER_API_KEY=$(< /data/wjy/OpenRouter_Token)
export OMNI_KIT_ACCEPT_EULA=YES
exec ./python.sh -u output/setup/run_unguided_sim_budget.py \
    --task pick_place --object banana --target plate_white --headless --gpu "$easg_gpu" \
    --model nvidia/nemotron-3.5-super-vl:free --reasoning-effort low --max-tokens 8192 \
    --chat-connection-mode first-recent --chat-recent-turns 1 --label-images \
    --prompt-template output/setup/nemotron_unguided_default_prompt.txt \
    --max-sim-seconds 103.5 --output "$easg_run"
