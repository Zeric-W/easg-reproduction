#!/bin/bash
set -euo pipefail
r=$1
parent=$(dirname "$r")
name=$(basename "$r")
cd "$parent"
python "$r/protocol/filelist.py"
manifest="$name/SHA256SUMS"
paths=$(mktemp)
trap 'rm -f "$paths"' EXIT
python - "$manifest" "$paths" <<'PY'
from pathlib import Path
import sys
m,out=map(Path,sys.argv[1:])
with out.open('wb') as f:
    for line in m.open():
        rel=line.rstrip('\n').split('  ',1)[1]
        f.write(rel.encode()+b'\0')
    f.write(str(m).encode()+b'\0')
PY
tar --dereference --no-recursion --null -I 'zstd -T4 -3' -cf "$name.tar.zst.inprogress" -T "$paths"
zstd -tq "$name.tar.zst.inprogress"
tar --zstd -tf "$name.tar.zst.inprogress" | python -c "import sys; paths=set(x.strip() for x in sys.stdin); assert sum('/seeds/' in p and p.endswith('/steps.jsonl') for p in paths)==1440; assert sum(p.endswith('/execution.mp4') for p in paths)==48; assert sum(p.endswith('/adapter_model.safetensors') for p in paths)==3"
mv "$name.tar.zst.inprogress" "$name.tar.zst"
sha256sum "$name.tar.zst" > "$name.tar.zst.sha256"
sha256sum --quiet -c "$name.tar.zst.sha256"
linkdir=/data/wjy/EASG/output/models/Qwen3.5-0.8B
ln -sfn "$parent/$name.tar.zst" "$linkdir/$name.tar.zst"
ln -sfn "$parent/$name.tar.zst.sha256" "$linkdir/$name.tar.zst.sha256"
