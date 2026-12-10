"""Run the two-node 70-epoch job, synchronize rank RNGs, and resume on failure."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path("/data/wujingyi/easg-c3-20261208")
PEER = os.environ.get("EASG_PEER_HOST", "easg-a800-peer")
MASTER = os.environ.get("EASG_MASTER_ADDR", "easg-a800-primary")
TOTAL = 34090
SLOT = "easg-c3-a800-worker"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", PEER]


def remote(*args, **kwargs):
    return subprocess.run([*SSH, *map(str,args)], check=True, **kwargs)


def latest():
    for folder in sorted((ROOT / "training").glob("checkpoint-*"), key=lambda p: int(p.name[11:]), reverse=True):
        required = ["optimizer.pt","scheduler.pt","adapter_config.json","adapter_model.safetensors",
                    "finetune_metadata.json","trainer_state.json",*[f"rng_state_{i}.pth" for i in range(8)]]
        if not all((folder / f).is_file() for f in required):
            continue
        # Each node owns a local SSD. Ranks 8..15 write their RNG state on the peer.
        if not all((folder / f"rng_state_{i}.pth").exists() for i in range(8,16)):
            fetch = subprocess.run(["rsync","-a",f"{PEER}:{folder}/rng_state_*.pth",str(folder) + "/"])
            if fetch.returncode or not all((folder / f"rng_state_{i}.pth").exists() for i in range(16)):
                continue
        state=json.loads((folder / "trainer_state.json").read_text())
        if state["global_step"] == int(folder.name[11:]) and state["max_steps"] == TOTAL:
            return folder


def busy(cmd):
    data=subprocess.check_output(cmd, text=True)
    return bool(data.strip())


def main():
    os.chdir(ROOT)
    status = ROOT / "training/finetune_metadata.json"
    complete = ROOT / "final.ready"
    if complete.exists():
        return
    # Stop only the peer unit managed by this launcher left behind after a failure.
    subprocess.run([*SSH,"systemctl","--user","stop",SLOT],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run([*SSH,"systemctl","--user","reset-failed",SLOT],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    folder = latest()
    if folder and folder.name == f"checkpoint-{TOTAL}" and status.exists():
        meta=json.loads(status.read_text())
        if meta["status"]=="completed" and meta["global_step"]==TOTAL:
            complete.write_text(folder.name+"\n")
            return
    query=["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"]
    if busy(query) or busy([*SSH,*query]):
        raise RuntimeError("Another GPU process is active on a selected node; will retry")
    if folder:
        remote("mkdir","-p",folder)
        subprocess.run(["rsync","-a",str(folder)+"/",f"{PEER}:{folder}/"],check=True)
    args = [str(folder)] if folder else []
    # --wait holds the peer SSH login open while its per-user service has a running GPU job.
    peer = subprocess.Popen([*SSH, "systemd-run","--user","--collect","--wait","--unit",SLOT,"--property=Type=exec",
           f"--property=WorkingDirectory={ROOT}",f"--setenv=EASG_MASTER_ADDR={MASTER}",f"--property=StandardOutput=append:{ROOT}/logs/node1.log",
           f"--property=StandardError=append:{ROOT}/logs/node1.log","/bin/bash",str(ROOT/"node.sh"),"1",*args])
    try:
        with (ROOT/"logs/node0.log").open("a") as log:
            p=subprocess.Popen(["/bin/bash",ROOT/"node.sh","0",*args],stdout=log,stderr=subprocess.STDOUT)
            try:
                last_activity = time.monotonic()
                size = 0
                while p.poll() is None:
                    time.sleep(15)
                    log_size = (ROOT/"logs/node0.log").stat().st_size
                    if log_size != size:
                        last_activity, size = time.monotonic(), log_size
                    if time.monotonic() - last_activity > 1200:
                        raise RuntimeError("No progress from the primary for 20 minutes")
                    if peer.poll() is not None and p.poll() is None:
                        # At successful teardown the primary may still be writing the root adapter.
                        p.wait(timeout=60)
                if p.returncode:
                    raise RuntimeError(f"Primary exited with code {p.returncode}")
            finally:
                if p.poll() is None:
                    p.terminate()
                    p.wait(timeout=60)
    finally:
        subprocess.run([*SSH,"systemctl","--user","stop",SLOT])
        peer.wait(timeout=60)
    folder=latest()
    meta=json.loads(status.read_text())
    state=json.loads((folder/"trainer_state.json").read_text())
    if not (state["epoch"]==70 and state["global_step"]==TOTAL and meta["status"]=="completed"):
        raise RuntimeError("Training stopped short of the final epoch")
    complete.write_text(folder.name+"\n")


if __name__ == "__main__":
    main()
