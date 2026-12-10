"""Run a paired drawer experiment with the archived native TCP policy."""
import argparse
import os
from pathlib import Path
import subprocess
import time

out = Path(__file__).resolve().parent
source = out.parent / "libero_spatial_tcp_frame_136220" / "tcp"
parser = argparse.ArgumentParser()
parser.add_argument("condition", choices=["drawer_task", "banana_task"])
parser.add_argument("gpu", type=int)
parser.add_argument("server_dir", type=Path)
parser.add_argument("--historical-budget", action="store_true", help="480 seconds from process start, as in the archive")
args = parser.parse_args()
subprocess.run(["curl", "--fail", "--silent", "--unix-socket", str(args.server_dir / "model.sock"),
                "http://localhost/health"], check=True)
destination = out / (args.condition + ("_wall480" if args.historical_budget else ""))
destination.mkdir(exist_ok=False)
text = (source / "easg_native/pick_place_banana/step_001/native_prompt.txt").read_text()
banana = next(line.removeprefix("Task: ") for line in text.splitlines() if line.startswith("Task: "))
instruction = "Push the drawer closed." if args.condition == "drawer_task" else banana
command = ["./python.sh", str(source/"protocol/native_trial.py"), "--headless", "--gpu", str(args.gpu),
           "--output", str(destination), "--provider", "local", "--model", "Qwen3.5-0.8B-tcp-step136220",
           "--local-socket", str(args.server_dir/"native.sock"), "--task", "close_drawer", "--instruction", instruction,
           "--max-task-steps", "1000000" if args.historical_budget else "40",
           "--wall-seconds", "480" if args.historical_budget else "1800", "--label-images", "--max-tokens", "128"]
env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
           OPENBLAS_NUM_THREADS="1", EASG_TRIAL_START_MONOTONIC=str(time.monotonic()))
with (destination / "isaac.log").open("w") as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
