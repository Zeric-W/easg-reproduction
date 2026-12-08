set -eu
r=$1
td=$2
v=/home/dex/.cache/easg-models/vllm-cu130/bin/python
until curl -sSf --unix-socket "$td/engine4.sock" http://localhost/health >/dev/null 2>&1; do sleep 2; done
"$v" "$r/protocol/bridge.py" "$td/engine4.sock" --warm output/models/Qwen3.5-0.8B/isaac_wall480_20261204/close_laptop/step_001 >"$r/easg_warmup.json"
ln -sfn "$td/engine4.sock" "$td/model.sock"
exec "$v" "$r/protocol/run_isaac.py" "$r" "$td" 1 3 5 > "$r/easg.log" 2>&1
