#!/bin/bash
set -euo pipefail
r=$1
name=${r##*/}
parent=$(dirname "$r")
dest="$PWD/output/models/Qwen3.5-0.8B"
python "$r/protocol/report.py"
cd "$parent"
find "$name" -type f ! -path "$name/merged/*" ! -path '*/__pycache__/*' ! -name SHA256SUMS ! -name '*.lock' -print0 | sort -z | xargs -0 sha256sum > "$name/SHA256SUMS"
sha256sum --quiet -c "$name/SHA256SUMS"
tar --exclude="$name/merged" --exclude='__pycache__' --exclude='*.lock' -I 'zstd -T4 -5' -cf "$name.tar.zst.tmp" "$name"
zstd -tq "$name.tar.zst.tmp"
tar --zstd -tf "$name.tar.zst.tmp" | python -c "import sys; f=[s.strip() for s in sys.stdin]; assert len([s for s in f if '/seeds/' in s and '/rollout_' in s and s.endswith('/steps.jsonl')])==480 and any(s.endswith('/adapter/adapter_model.safetensors') for s in f)"
mv "$name.tar.zst.tmp" "$name.tar.zst"
sha256sum "$name.tar.zst" > "$name.tar.zst.sha256"
sha256sum --quiet -c "$name.tar.zst.sha256"
ln -sfn "$parent/$name.tar.zst" "$dest/$name.tar.zst"
ln -sfn "$parent/$name.tar.zst.sha256" "$dest/$name.tar.zst.sha256"
