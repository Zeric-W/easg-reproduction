"""Show the actual paired observations and gripper counts from the camera swap."""
import csv
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from analyze import out, repo, read

data=list(csv.DictReader((out/"camera_swap.csv").open()))
counts=Counter((r["external"],r["wrist"]) for r in data if float(r["requested_grip"])==0)
denom=Counter((r["external"],r["wrist"]) for r in data)
assert set(denom.values())=={11}
sample=next(r for r in data if r["isaac_step"]=="25")
libero=repo/"libero-finetune-easg/data/training_data/libero_spatial"
with (libero/"samples.jsonl").open() as f:
    for line in f:
        row=json.loads(line)
        m=row["metadata"]
        if (m["task_slug"],m["demo"],m["observation_frame_index"])==(sample["libero_task"],sample["libero_demo"],int(sample["libero_frame"])):
            break
    else:
        raise ValueError("Paired LIBERO sample missing")
isaac=repo/"output/physics_diagnostics/pick_place_banana/regrasp_physics_placement/step_025"
fig=plt.figure(figsize=(9,4.5),layout="constrained")
left,right=fig.subfigures(1,2,width_ratios=[1,1.05])
axes=left.subplots(2,2)
for i,(label,paths) in enumerate([("LIBERO",[libero/p for p in row["images"]]),("Isaac",[isaac/"external.png",isaac/"wrist.png"])]):
    for j,p in enumerate(paths):
        with Image.open(p) as v:
            img=v.convert("RGB").resize((128,128),Image.Resampling.BILINEAR)
        ax=axes[i,j]
        ax.imshow(img,interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if j==0:
            ax.set_ylabel(label)
        if i==0:
            ax.set_title(["External RGB","Wrist RGB"][j],fontsize=11)
left.suptitle("One pair of held-object observations",fontsize=12)
ax=right.subplots()
mat=np.array([[counts[(ext,wrist)] for wrist in "IL"] for ext in "IL"])
ax.imshow(mat,cmap="Blues",vmin=0,vmax=11)
for i in range(2):
    for j in range(2):
        ax.text(j,i,f"{mat[i,j]} / 11",ha="center",va="center",color="white" if mat[i,j]>6 else "#10243B",fontsize=16)
ax.set_xticks([0,1],["Isaac","LIBERO"]); ax.set_yticks([0,1],["Isaac","LIBERO"])
ax.set_xlabel("Wrist RGB source"); ax.set_ylabel("External RGB source")
ax.set_title("Paired states predicting closed jaws\nIsaac task and proprioception fixed",fontsize=12)
fig.savefig(out/"camera_swap.png",dpi=180)
