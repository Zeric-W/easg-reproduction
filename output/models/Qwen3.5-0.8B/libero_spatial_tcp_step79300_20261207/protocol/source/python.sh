#!/usr/bin/env bash
set -e

easg_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

unset PYTHONHOME PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export VIRTUAL_ENV="$easg_root/output/.isaac-cached"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$easg_root/output/setup/isaac-runtime-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.json}
export TMPDIR="$easg_root/output/setup/isaac-tmp"
export XDG_CACHE_HOME="$easg_root/output/setup/isaac-cache"
export XDG_RUNTIME_DIR="$easg_root/output/setup/isaac-xdg"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
mkdir -p -m 700 "$XDG_RUNTIME_DIR"

exec "$VIRTUAL_ENV/bin/python" "$@"
