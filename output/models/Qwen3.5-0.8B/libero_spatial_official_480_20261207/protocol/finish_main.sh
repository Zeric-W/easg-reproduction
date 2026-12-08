#!/bin/bash
set -euo pipefail
r=$1
for pair in '207 6' '7 4' '107 3'; do
    read -r seed gpu <<< "$pair"
    while [[ $(find "$r/seeds/seed_$seed/libero_spatial" -path '*/rollout_*/summary.json' | wc -l) -lt 160 ]]; do sleep 10; done
    systemctl --user stop "easg-official-engine-$gpu.service"
done
/home/dex/miniconda3/bin/python "$r/protocol/report.py" --main-only
