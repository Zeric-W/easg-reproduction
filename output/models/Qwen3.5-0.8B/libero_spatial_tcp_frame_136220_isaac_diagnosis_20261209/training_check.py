"""Read raw demo joint positions and the exact labels of the 136220 TCP run."""
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[3]
archive = out.parent / "libero_spatial_tcp_frame_136220"
# The project's existing reader validates every joint offset against the logged arm state.
sys.path.insert(0,str(repo / "experiments/tcp_compass_two"))
from audit_drawer import read_joints

manifest = repo/"libero-finetune-easg/data/training_data/libero_spatial/samples.jsonl"
expected = json.loads((archive/"training/data_audit.json").read_text())["manifests"]["tcp"]
digest = hashlib.sha256()
demos = defaultdict(list)
instructions = set()
with manifest.open("rb") as f:
    for line in f:
        digest.update(line)
        row = json.loads(line)
        m = row["metadata"]
        assert row["answer"] == row["messages"][-1]["content"][0]["text"]
        demos[m["task_slug"],m["demo"]].append(float(row["answer"].split("|")[-1]))
        instructions.add(m["instruction"])
assert digest.hexdigest() == expected
tracks = read_joints(repo, demos)
with (out/"training_joints.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=tracks[0])
    writer.writeheader()
    writer.writerows(tracks)
top = [x for x in tracks if "top_drawer" in x["task"] and x["drawer"]=="top"]
a = [g for seq in demos.values() for g in seq]
results = dict(manifest_sha256=expected,frames=len(a),demos=len(demos),instructions=sorted(instructions),
    grip_label_counts=dict(Counter(a)), demos_with_close=sum(0 in seq for seq in demos.values()),
    demos_with_close_then_open=sum(0 in seq and 1 in seq[seq.index(0)+1:] for seq in demos.values()),
    cabinet_tracks=len(tracks), max_joint_index_validation_error=max(t["qpos_observation_max_error"] for t in tracks),
    open_at_least_10cm_then_close_within_5mm=sum(t["ten_cm_then_half_cm"] for t in tracks),
    top_drawer_demos=len(top), top_drawer_start_range_cm=[min(r["start_cm"] for r in top),max(r["start_cm"] for r in top)],
    top_drawer_end_range_cm=[min(r["end_cm"] for r in top),max(r["end_cm"] for r in top)],
    top_drawer_max_retraction_cm=max(t["max_closing_travel_cm"] for t in top))
(out/"training_check.json").write_text(json.dumps(results,indent=2))
print(json.dumps({k:v for k,v in results.items() if k!="instructions"},indent=2))
