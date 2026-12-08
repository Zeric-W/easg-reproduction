set -euo pipefail
run=$1
snapshot=$2
name=$(basename "$run")
destination="$(dirname "$run")/$name.tar.zst"
test -s "$run/README.md"
test -s "$run/verification/artifacts.json"
test -s "$run/easg_checkpoint_comparison.csv"
test -s "$run/libero_spatial/paired_states.csv"
test -s "$snapshot/adapter_model.safetensors"
test ! -e "$destination"
tar --exclude="$name/merged" --exclude='*/__pycache__' --exclude='*/.episode_*.lock'     --use-compress-program='zstd -T3 -3' -cf "$destination.partial"     -C "$(dirname "$run")" "$name"     -C "$(dirname "$(dirname "$snapshot")")" "eval_snapshots/$(basename "$snapshot")"
zstd -tq "$destination.partial"
tar --use-compress-program=zstd -tf "$destination.partial" >"$destination.contents.partial"
rg -Fx "$name/README.md" "$destination.contents.partial" >/dev/null
rg -Fx "$name/libero_spatial/paired_states.csv" "$destination.contents.partial" >/dev/null
rg -Fx "eval_snapshots/$(basename "$snapshot")/adapter_model.safetensors" "$destination.contents.partial" >/dev/null
mv "$destination.partial" "$destination"
mv "$destination.contents.partial" "$destination.contents"
(cd "$(dirname "$run")" && sha256sum "$name.tar.zst" > "$name.tar.zst.sha256" && sha256sum -c "$name.tar.zst.sha256")
ls -lh "$destination"
