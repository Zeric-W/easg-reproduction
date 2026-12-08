set -eu
r=$1
td=$2
v=/home/dex/.cache/easg-models/vllm-cu130/bin/python
until curl -sSf --unix-socket "$td/engine4.sock" http://localhost/health >/dev/null 2>&1; do systemctl --user is-active --quiet easg-15600-engine4; sleep 3; done
"$v" "$r/protocol/bridge.py" "$td/engine4.sock" --warm output/models/Qwen3.5-0.8B/isaac_wall480_20261204/close_laptop/step_001 > "$r/easg_warmup.json"
ln -s "$td/engine4.sock" "$td/model.sock"
exec "$v" "$r/protocol/isaac_suite.py" "$r/easg" "$td" --gpus 0 2 4 --max-tokens 1024 >"$r/easg.log" 2>&1
