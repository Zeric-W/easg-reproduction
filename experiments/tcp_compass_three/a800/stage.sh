#!/usr/bin/env bash
set -euo pipefail
root=/data/wujingyi/easg-c3-20261208
cd "$root"
peer_host=${EASG_PEER_HOST:-easg-a800-peer}
ssh -o BatchMode=yes "$peer_host" "mkdir -p $root/{base,transfer,suite,logs}"
# The local rsync uploads publish each file by atomic rename.
while [[ ! -f transfer/runtime.tar.zst || ! -f transfer/spatial-sft.tar.zst || ! -f transfer/overlay.tar.zst || ! -f base/vocab.json ]]; do sleep 8; done
sha256sum -c archives.sha256
rsync -a --exclude=.cache base suite node.sh unpack.sh manifests.sha256 archives.sha256 "$peer_host":"$root/"
rsync -a transfer/{runtime,spatial-sft,overlay}.tar.zst "$peer_host":"$root/transfer/"
ssh -o BatchMode=yes "$peer_host" "cd $root && sha256sum -c archives.sha256 && bash unpack.sh" > logs/stage-peer.log 2>&1 &
peer_pid=$!
bash unpack.sh > logs/stage-primary.log 2>&1
wait "$peer_pid"
touch stage.ready
exec /usr/bin/python3 cluster.py
