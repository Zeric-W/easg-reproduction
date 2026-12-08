"""Run the same EASG cases in non-thinking mode using the available rendering cards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path.cwd()/"output/setup/qwen35_08b_wall"))
from suite import CASES

SCRIPTS = Path(__file__).resolve().parent
OPTIONS = dict(pair for lane in CASES for pair in lane)
ORDER = [lane[i][0] for i in range(2) for lane in CASES]


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_case(case, gpu, cores, args):
    p = args.output / case
    p.mkdir()
    socket = args.sockets / f"{case}-{os.getpid()}.sock"
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    command = ["taskset", "-c", ",".join(map(str,cores)), "./python.sh", str(SCRIPTS/"native_trial.py"),
               "--headless", "--gpu", str(gpu), "--output", str(p), "--provider", "local",
               "--local-socket", str(socket), "--model", "Qwen3.5-0.8B-EASG-official-Spatial", "--label-images",
               "--chat-connection-mode", "first-recent", "--chat-recent-turns", "1",
               "--max-tokens", str(args.max_tokens), "--max-task-steps", "1000000",
               "--wall-seconds", "480", *OPTIONS[case]]
    with (p/"bridge.log").open("w") as blog, (p/"isaac.log").open("w") as log:
        bridge_args=[sys.executable, str(SCRIPTS/"bridge.py"), str(args.sockets/"model.sock"),
                     "--listen", str(socket)]
        if args.stream_progress:
            bridge_args.extend(["--stream-progress", str(p)])
        bridge = subprocess.Popen(bridge_args, stdout=blog,stderr=subprocess.STDOUT)
        try:
            while not socket.exists():
                if bridge.poll() is not None:
                    raise RuntimeError(f"bridge failed for {case}")
                time.sleep(0.1)
            started = utc()
            start = time.monotonic()
            env["EASG_TRIAL_START_MONOTONIC"] = repr(start)
            if args.stream_progress:
                (p/"deadline_monotonic.txt").write_text(repr(start+480))
            proc = subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            print(started, "start", case, "renderer", gpu, flush=True)
            try:
                rc = proc.wait(timeout=515)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            elapsed = time.monotonic() - start
        finally:
            bridge.terminate()
            bridge.wait(timeout=10)
            socket.unlink(missing_ok=True)
    record = dict(pid=proc.pid, gpu=gpu, started_at=started, process_exited_at=utc(),
                  process_wall_s_including_shutdown=elapsed, returncode=rc, command=command)
    (p/"process.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record["process_exited_at"], "finish", case, rc, (p/"trial_timing.json").is_file(), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda x: Path(x).resolve())
    parser.add_argument("sockets", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--cases", nargs="+", choices=ORDER, default=ORDER)
    parser.add_argument("--stream-progress",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gpus=args.gpus
    assert len(gpus)==len(set(gpus))
    cpus=sorted(os.sched_getaffinity(0))
    def lane(i):
        cores=cpus[i*len(cpus)//len(gpus):(i+1)*len(cpus)//len(gpus)]
        for case in args.cases[i::len(gpus)]:
            run_case(case,gpus[i],cores,args)
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        tasks=[]
        for i in range(len(gpus)):
            tasks.append(executor.submit(lane,i))
            time.sleep(1)
        for task in tasks:
            task.result()


if __name__=="__main__":
    main()
