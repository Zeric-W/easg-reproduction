#!/bin/bash
set -euo pipefail
r=$1
export PATH="/home/dex/miniconda3/bin:/usr/local/bin:/usr/bin:/bin"
while systemctl --user is-active --quiet easg-official-reference.service; do sleep 12; done
test -n "$(find "$r/verification/official_hf_seed7_task0_state0" -path '*/rollout_*/summary.json' -print -quit)"
exec /bin/bash "$r/protocol/archive.sh" "$r"
