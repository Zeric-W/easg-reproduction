set -eu
run=$1;td=$2
while systemctl --user is-active --quiet easg-15600-isaac; do sleep 5; done
exec /home/dex/.cache/easg-models/vllm-cu130/bin/python "$run/protocol/native_suite.py" "$run/easg_native" "$td" --gpus 0 2 4 --max-tokens 128 >"$run/easg_native.log" 2>&1
