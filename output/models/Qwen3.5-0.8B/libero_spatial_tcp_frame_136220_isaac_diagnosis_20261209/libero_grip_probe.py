"""Domain reference on four stages of the longest closed interval in demos 0 and 1 per task."""
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

out = Path(__file__).resolve().parent
repo = out.parents[3]
proto = out.parent/"libero_spatial_tcp_frame_136220/tcp/protocol"
sys.path.insert(0,str(proto))
from libero_policy import Policy
policy = Policy(sys.argv[1], list(json.loads((proto/"alphabet.json").read_text()).values()))
dataset = repo/"libero-finetune-easg/data/training_data/libero_spatial"
demos = defaultdict(list)
with (dataset/"samples.jsonl").open() as f:
    for line in f:
        row=json.loads(line)
        m=row["metadata"]
        if m["demo"] in {"demo_0", "demo_1"}:
            demos[m["task_slug"],m["demo"]].append(row)
assert len(demos)==20
with (out/"libero_grip_probe.csv").open("w",newline="") as f:
    fields=["task","demo","stage","frame","expected_grip","predicted_grip","answer","prediction"]
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    for (task,demo),rows in sorted(demos.items()):
        labels=[float(r["answer"].split("|")[-1]) for r in rows]
        intervals = [list(group) for label,group in groupby(range(len(rows)),key=labels.__getitem__) if label==0]
        closed=max(intervals,key=len)
        selected=[("last_open_before_close",closed[0]-1),("first_close",closed[0]),
                  ("mid_closed",closed[len(closed)//2]),("first_reopen",closed[-1]+1)]
        for stage,idx in selected:
            if not 0<=idx<len(rows):
                continue
            row=rows[idx]
            images=[]
            for p in row["images"]:
                with Image.open(dataset/p) as image:
                    images.append(np.array(image.convert("RGB")))
            pred=policy.predict(row["prompt"],images)["prediction"].strip()
            writer.writerow(dict(task=task,demo=demo,stage=stage,frame=idx,expected_grip=labels[idx],
                                 predicted_grip=float(pred.split("|")[-1]),answer=row["answer"],prediction=pred))
            f.flush()
