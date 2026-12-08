set -eu
base=$1
long=$2
sockets=$3
while systemctl --user is-active -q easg-08b-thinking-retry.service; do sleep 3; done
for name in pick_place_banana occluded_banana_place occluded_banana_switch_book_side_hint occluded_banana_switch_book close_drawer close_laptop grasp_cucumber grasp_cube; do
    test -s "$base/$name/trial_timing.json" && test -s "$base/$name/process.json" || exit 3
done
exec /home/dex/.cache/easg-models/vllm-cu130/bin/python output/setup/qwen35_08b_wall/retest.py "$long" "$sockets" --gpus 0 2 4 --max-tokens 12288
