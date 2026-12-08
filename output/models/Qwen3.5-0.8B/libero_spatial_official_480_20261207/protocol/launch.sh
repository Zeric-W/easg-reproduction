#!/bin/bash
set -eu
r=$1
td=/tmp/easg-official-spatial-dec07
mkdir -p "$td"
for sv in 3 4 6; do
  systemd-run --user --collect --unit="easg-official-engine-$sv" --working-directory="$PWD" /bin/bash "$r/protocol/serve.sh" "$r" "$td" "$sv" "engine$sv"
done
render=(1 3 4 5 6 1 3 4 5 1 3 4 5 6)
for group in "7 4" "107 3" "207 6"; do
  read -r seed sv <<<"$group"
  for lane in "${!render[@]}"; do
    systemd-run --user --quiet --collect --unit="easg-official-s$seed-l$lane" --working-directory="$PWD" /bin/bash "$r/protocol/worker.sh" "$r" "$td" "engine$sv" "${render[$lane]}" "$lane" "$seed"
  done
done
