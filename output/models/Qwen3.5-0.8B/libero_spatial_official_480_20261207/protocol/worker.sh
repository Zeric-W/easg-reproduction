set -eu
r=$1;td=$2;tag=$3;gpu=$4;lane=$5;seed=$6
mkdir -p "$r/libero_logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
until curl -sSf --unix-socket "$td/$tag.sock" http://localhost/health >/dev/null 2>&1; do sleep 2; done
exec "$PWD/output/.libero-sim/bin/python" "$r/protocol/libero_worker.py" "$r" "$td/$tag.sock" "$gpu" "$lane" "$seed" >"$r/libero_logs/seed-$seed-lane-$lane.log" 2>&1
