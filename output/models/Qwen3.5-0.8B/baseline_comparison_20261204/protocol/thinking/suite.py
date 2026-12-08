"""Run eight independent real-time trials on four renderer GPUs with one warm vLLM engine."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


CASES = [
    [("pick_place_banana", ["--object", "banana"]),
     ("occluded_banana_switch_book", ["--book-occlusion", "switch-to-book"])],
    [("occluded_banana_place", ["--book-occlusion", "place-banana"]),
     ("close_drawer", ["--task", "close_drawer"])],
    [("occluded_banana_switch_book_side_hint", ["--book-occlusion", "switch-to-book", "--book-side-grasp-hint"]),
     ("close_laptop", ["--task", "close_laptop"])],
    [("grasp_cube", ["--task", "grasp", "--object", "cube"]),
     ("grasp_cucumber", ["--task", "grasp", "--object", "cucumber"])],
]
here = Path(__file__).resolve().parent
engine_python = Path(sys.executable)


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_lane(lane, gpu, cores, base, sockets):
    bridge_socket = sockets / f"lane-{lane}.sock"
    cpu_list = ",".join(map(str, cores))
    with (base / f"bridge-{lane}.log").open("w") as blog:
        bridge = subprocess.Popen([engine_python, here / "bridge.py", sockets / "model.sock",
                                   "--listen", bridge_socket], stdout=blog, stderr=subprocess.STDOUT)
        try:
            while not bridge_socket.exists():
                if bridge.poll() is not None:
                    raise RuntimeError(f"bridge {lane} failed")
                time.sleep(0.1)
            for name, options in CASES[lane]:
                out = base / name
                out.mkdir()
                env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUNBUFFERED": "1",
                       "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
                command = ["taskset", "-c", cpu_list, "./python.sh", str(here / "trial.py"),
                           "--headless", "--gpu", str(gpu), "--output", str(out),
                           "--provider", "local", "--local-socket", str(bridge_socket),
                           "--model", "Qwen/Qwen3.5-0.8B", "--label-images",
                           "--chat-connection-mode", "first-recent", "--chat-recent-turns", "1",
                           "--max-tokens", "1024", "--max-task-steps", "1000000",
                           "--wall-seconds", "480", *options]
                with (out / "isaac.log").open("w") as log:
                    started_at = utc()
                    start = time.monotonic()
                    env["EASG_TRIAL_START_MONOTONIC"] = repr(start)
                    proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    print(f"{started_at} start {name} on GPU {gpu}", flush=True)
                    try:
                        rc = proc.wait(timeout=515)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        rc = proc.wait()
                    elapsed = time.monotonic() - start
                completed = utc()
                (out / "process.json").write_text(json.dumps(dict(
                    pid=proc.pid, gpu=gpu, started_at=started_at, process_exited_at=completed,
                    process_wall_s_including_shutdown=elapsed, returncode=rc, command=command
                ),indent=2)+"\n")
                print(f"{completed} end {name} rc={rc} timing={(out/'trial_timing.json').exists()}",flush=True)
        finally:
            bridge.terminate()
            bridge.wait(timeout=15)


def main():
    base = Path(sys.argv[1]).resolve()
    sockets = Path(sys.argv[2]).resolve()
    gpus = list(map(int, sys.argv[3].split(",")))
    cores = sorted(os.sched_getaffinity(0))
    lanes = len(CASES)
    assert len(set(gpus)) == lanes
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        futures = []
        for lane in range(lanes):
            part = cores[lane*len(cores)//lanes:(lane+1)*len(cores)//lanes]
            futures.append(pool.submit(run_lane,lane,gpus[lane],part,base,sockets))
            time.sleep(1)
        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
