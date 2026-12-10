"""Cross the images, pose/grip text, and instruction on 11 pairs of closed-grip reference states."""
import csv
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

from probe import Policy, alphabet, diagnostic, out, prompt_for, repo, task_text, views

dataset = repo/"libero-finetune-easg/data/training_data/libero_spatial"
policy = Policy(sys.argv[1],alphabet)
demos = {}
with (dataset/"samples.jsonl").open() as f:
    for line in f:
        row = json.loads(line)
        m=row["metadata"]
        if m["demo"] in {"demo_0","demo_1"}:
            demos.setdefault((m["task_slug"],m["demo"]),[]).append(row)
tasks = sorted(set(k[0] for k in demos))
# One paired observation per diagnostic action: closing, early lift, carry, lowering.
pairs = [(task, "demo_0") for task in tasks] + [(tasks[0], "demo_1")]
split_views = "--views" in sys.argv[2:]
filename = "camera_swap.csv" if split_views else "input_swap.csv"
with (out/filename).open("w",newline="") as f:
    writer = csv.writer(f)
    sources = ["external", "wrist"] if split_views else ["images","state","instruction"]
    writer.writerow(["isaac_step","libero_task","libero_demo","libero_frame",*sources,"requested_grip","prediction"])
    for i,key in enumerate(pairs):
        frames = demos[key]
        labels = [float(r["answer"].split("|")[-1]) for r in frames]
        intervals = [list(g) for grip,g in itertools.groupby(range(len(frames)),key=labels.__getitem__) if grip==0]
        interval = max(intervals,key=len)
        idx = interval[round(i*(len(interval)-1)/(len(pairs)-1))]
        lib = frames[idx]
        step=22+i
        folder = diagnostic / f"step_{step:03d}"
        assert float(lib["answer"].split("|")[-1])==0 and json.loads((folder/"action.json").read_text())["gripper"]["state"]==0
        lib_views=[]
        for name in lib["images"]:
            with Image.open(dataset/name) as img:
                lib_views.append(np.array(img.convert("RGB")))
        isaac_views=views(folder)
        img_src={"I":isaac_views,"L":lib_views}
        instructions={"I":task_text["pick_place_banana"],"L":lib["metadata"]["instruction"]}
        texts={"L":lib["prompt"],"I":prompt_for(folder,instructions["I"])}
        if split_views:
            sources=list(itertools.product("LI",repeat=2))
            for external,wrist in (sources if i%2==0 else reversed(sources)):
                pixels=[img_src[external][0],img_src[wrist][1]]
                pred=policy.predict(texts["I"],pixels)["prediction"].strip()
                writer.writerow([step,*key,idx,external,wrist,float(pred.split("|")[-1]),pred])
                f.flush()
            continue
        conditions=list(itertools.product("LI",repeat=3))
        if i%2:
            conditions.reverse()
        for img,state,instr in conditions:
            text=re.sub(r"(?m)^Task: .*?$",lambda _: "Task: "+instructions[instr],texts[state])
            assert text==prompt_for(folder,instructions[instr]) if state=="I" else text.replace(instructions[instr],instructions["L"])==lib["prompt"]
            prediction=policy.predict(text,img_src[img])["prediction"].strip()
            writer.writerow([step,*key,idx,img,state,instr,float(prediction.split("|")[-1]),prediction])
            f.flush()
