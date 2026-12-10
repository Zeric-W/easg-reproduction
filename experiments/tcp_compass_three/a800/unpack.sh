#!/usr/bin/env bash
set -euo pipefail
cd /data/wujingyi/easg-c3-20261208
mkdir -p runtime overlay data logs
for entry in runtime overlay spatial-sft; do
    case "$entry" in
        runtime) dir=runtime ;;
        overlay) dir=overlay ;;
        spatial-sft) dir=data ;;
    esac
    if [[ ! -f "transfer/$entry.unpacked" ]]; then
        tar --zstd -xf "transfer/$entry.tar.zst" -C "$dir"
        touch "transfer/$entry.unpacked"
    fi
done
if [[ ! -e data/tcp/images ]]; then ln -s ../shared/images data/tcp/images; fi
sha256sum -c manifests.sha256
export PYTHONPATH="$PWD/overlay"
export LD_LIBRARY_PATH="$PWD/runtime/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
runtime/bin/python - <<'PY'
import torch, transformers, peft
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
assert q.is_fast_path_available and torch.cuda.get_device_capability() == (8,0)
print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name(),flush=True)
from causal_conv1d import causal_conv1d_fn
x=torch.randn(2,16,32,device='cuda',dtype=torch.bfloat16,requires_grad=True)
w=torch.randn(16,3,device='cuda',dtype=torch.bfloat16,requires_grad=True)
causal_conv1d_fn(x,w).sum().backward()
print("A800 causal convolution forward/backward passed",flush=True)
PY
