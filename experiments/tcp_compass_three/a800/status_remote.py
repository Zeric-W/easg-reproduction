"""Report durable progress across a node or SSH restart."""
import json, re, os
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path("/data/wujingyi/easg-c3-20261208")
log=ROOT / "logs/node0.log"
step=0
maximum=None
tail=""
if log.is_file() and log.stat().st_size:
    with log.open("rb") as f:
        f.seek(max(0,log.stat().st_size-65536))
        tail=f.read().decode(errors="replace")
    matches=re.findall(r"(\d+)/(\d+)\s+\[",tail)
    if matches:
        step,maximum=map(int,matches[-1])
loss=ROOT / "training/loss_components.jsonl"
sample={}
if loss.is_file():
    with loss.open("rb") as f:
        f.seek(max(0,loss.stat().st_size-5000))
        for line in reversed(f.read().splitlines()):
            try:
                sample=json.loads(line)
                break
            except ValueError:
                pass
    step=max(step,sample.get("step",0))
checkpoints=[]
for d in (ROOT / "training").glob("checkpoint-*"):
    if all((d/f).is_file() for f in ("finetune_metadata.json","adapter_config.json","adapter_model.safetensors","trainer_state.json")):
        checkpoints.append(int(d.name.split("-")[1]))
print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), dataset_ready=(ROOT/"stage.ready").is_file(),
    final_ready=(ROOT/"final.ready").is_file(),step=step,target=maximum,epoch=sample.get("epoch"),loss=sample.get("loss"),
    checkpoints=sorted(checkpoints),log_tail=tail[-600:])))
