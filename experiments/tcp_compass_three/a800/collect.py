"""Mirror live progress locally, then atomically deliver the verified epoch-70 checkpoint to evaluation."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

DST = os.environ.get("EASG_TRAIN_HOST", "easg-a800-primary")
REMOTE = "/data/wujingyi/easg-c3-20261208"
SSH = ["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-o","ConnectionAttempts=3",
       "-o","ControlMaster=auto","-o","ControlPath=/tmp/easg-c3-manage-%C","-o","ControlPersist=240"]
TARGET = 34090


def fetch(src, dest):
    subprocess.run(["rsync","-a","--partial","-e"," ".join(SSH),DST+":"+REMOTE+"/"+src,str(dest)],check=True)


def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def main(run):
    if (run/"training/finetune_metadata.json").exists():
        return
    parent=run/"training-progress.json"
    history=run/"training-progress.jsonl"
    while True:
        response=subprocess.check_output([*SSH,DST,"python3",REMOTE+"/status_remote.py"],text=True,timeout=40)
        rec=json.loads(response)
        # Use only observed advancing training steps to estimate the training finish.
        now=datetime.fromisoformat(rec["utc"])
        old=[]
        if history.exists() and rec["step"]:
            for line in history.read_text().splitlines()[-80:]:
                point=json.loads(line)
                age=(now-datetime.fromisoformat(point["utc"])).total_seconds()
                if 50 <= age <= 1800 and 0 < point["step"] < rec["step"]:
                    old.append((age,point))
        if old:
            seconds, start=old[0]
            rate=(rec["step"]-start["step"])/seconds
            rec["samples_per_second"]=round(128*rate,2)
            china=timezone(timedelta(hours=8))
            training_ends=now+timedelta(seconds=(TARGET-rec["step"])/rate)
            rec["seconds_per_update"]=round(1/rate,3)
            rec["rate_window_seconds"]=round(seconds)
            rec["training_eta_beijing"]=training_ends.astimezone(china).isoformat(timespec="minutes")
            rec["full_results_estimate_beijing"]=[(training_ends+timedelta(minutes=m)).astimezone(china).isoformat(timespec="minutes") for m in (75,120)]
            rec["evaluation_budget_minutes"]=[75,120]
        write(parent,rec)
        with history.open("a") as f:
            f.write(json.dumps({k:v for k,v in rec.items() if k!="log_tail"})+"\n")
        if rec["final_ready"]:
            break
        time.sleep(90)
    if TARGET not in rec["checkpoints"]:
        raise RuntimeError("Remote completion flag and checkpoint list disagree")
    dest=run/"incoming-training"
    dest.mkdir(exist_ok=True)
    fetch(f"training/checkpoint-{TARGET}", dest)
    for filename in ("finetune_metadata.json","adapter_config.json","adapter_model.safetensors","loss_components.jsonl"):
        fetch("training/"+filename,dest)
    fetch("logs/node0.log",run/"train.log")
    for name in ("node.sh","cluster.py","manifests.sha256","archives.sha256"):
        fetch(name,run/"protocol/cluster")
    expected=subprocess.check_output([*SSH,DST,"sha256sum",REMOTE+f"/training/checkpoint-{TARGET}/adapter_model.safetensors"],text=True).split()[0]
    folder=dest/f"checkpoint-{TARGET}"
    for f in (folder/"adapter_model.safetensors",dest/"adapter_model.safetensors"):
        if hashlib.sha256(f.read_bytes()).hexdigest()!=expected:raise ValueError("Adapter checksum mismatch")
    state=json.loads((folder/"trainer_state.json").read_text())
    if state["epoch"]!=70 or state["global_step"]!=TARGET or not all((folder/f"rng_state_{i}.pth").is_file() for i in range(16)):
        raise ValueError("Incomplete distributed checkpoint")
    dest.rename(run/"training")
    print("Transferred and verified",TARGET,expected,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    # An open SSH session also keeps the training node's user service manager alive.
    guard=subprocess.Popen([*SSH,"-o","ServerAliveInterval=30","-o","ServerAliveCountMax=3",DST,
        "while [ ! -f "+REMOTE+"/final.ready ]; do sleep 45; done"])
    try:
        main(args.run)
    finally:
        if guard.poll() is None:
            guard.terminate()
        guard.wait(timeout=20)
