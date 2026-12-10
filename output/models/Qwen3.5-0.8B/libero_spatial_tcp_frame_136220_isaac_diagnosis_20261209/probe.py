"""Paired inference on frozen Isaac observations and an independent successful banana recovery."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

out = Path(__file__).resolve().parent
archive = out.parent / "libero_spatial_tcp_frame_136220/tcp"
repo = out.parents[3]
sys.path.insert(0, str(archive / "protocol"))
from libero_policy import Policy
from tcp_action import TCP_IN_HAND
from evaluate import format_prompt_vector

alphabet = list(json.loads((archive/"protocol/alphabet.json").read_text()).values())
template = (archive/"protocol/suite/prompt.txt").read_text()
native = archive/"easg_native"
tasks = ["pick_place_banana", "close_drawer"]
task_text = {task: next(s[6:] for s in (native/task/"step_001/native_prompt.txt").read_text().splitlines()
                        if s.startswith("Task: ")) for task in tasks}
diagnostic = repo/"output/physics_diagnostics/pick_place_banana/regrasp_physics_placement"

def load(path):
    return json.loads(path.read_text())

def views(folder):
    result = []
    for name in ["external", "wrist"]:
        with Image.open(folder/f"{name}.png") as img:
            result.append(np.array(img.convert("RGB").resize((128,128), Image.Resampling.BILINEAR)))
    return result

def prompt_for(folder, instruction):
    state = load(folder/"observation.json")
    T = np.array(state["tcp_world"])
    q = Rotation.from_matrix(T[:3,:3] @ TCP_IN_HAND.T).as_quat()
    if q[0] < 0:
        q = -q
    n = np.linalg.norm(q[:3])
    rot = q[:3] * (2*np.arccos(np.clip(q[3],-1,1))/n) if n>1e-9 else np.zeros(3)
    return template.format(instruction=instruction, active_arm="right", current_gripper=f"{np.clip(state['gripper_width_m']/.08,0,1):.2f}",
                           current_ee_position=format_prompt_vector(T[:3,3]), current_ee_axis_angle=format_prompt_vector(rot))

def delta(direction, distance):
    v = np.asarray(direction, dtype=float)
    return v * (distance / np.linalg.norm(v)) if np.linalg.norm(v) else np.zeros(3)

def query(job, socket):
    case, folder, variant, instruction, ref = job
    text = prompt_for(folder, instruction)
    if (folder/"native_prompt.txt").exists():
        archived = (folder/"native_prompt.txt").read_text()
        assert text == re.sub(r"(?m)^Task: .*?$", lambda _: "Task: "+instruction, archived), folder
    policy = Policy(socket, alphabet)
    pred = policy.predict(text, views(folder))["prediction"].strip()
    _, tr, _, grip = pred.split("|")
    dx,dy,dz,cm = map(float,tr.split(","))
    v = delta([dx,dy,dz], cm)
    target = ref["translation"]
    w = delta(target["direction"],target["distance_cm"])
    alignment = float(v@w/(np.linalg.norm(v)*np.linalg.norm(w))) if np.linalg.norm(v)*np.linalg.norm(w)>0 else None
    phase = (folder/"diagnostic_command.txt").read_text().splitlines()[0] if (folder/"diagnostic_command.txt").exists() else ""
    rv = np.array(load(folder/"observation.json")["tcp_world"])[:3,:3]@v
    return dict(case=case, step=int(folder.name[5:]), variant=variant, instruction=instruction, phase=phase, prediction=pred,
                archived_prediction=load(folder/"native_prediction.json")["prediction"].strip() if (folder/"native_prediction.json").exists() else "",
                ref_grip=ref["gripper"]["state"], predicted_grip=float(grip), tcp_dx_cm=v[0], tcp_dy_cm=v[1], tcp_dz_cm=v[2],
                world_dx_cm=rv[0], world_dy_cm=rv[1], world_dz_cm=rv[2], ref_translation_cosine=alignment,
                ref_translation_error_cm=np.linalg.norm(v-w))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("socket", type=Path)
    socket = parser.parse_args().socket
    jobs = []
    for task, other in [tasks, tasks[::-1]]:
        for a in sorted((native/task).glob("step_*/action.json")):
            conditions = [("original", task_text[task]), ("swapped_instruction", task_text[other])]
            if int(a.parent.name[5:]) % 2 == 0:
                conditions.reverse()
            conditions.append(("repeat_original", task_text[task]))
            for name, instruction in conditions:
                jobs.append((task,a.parent,name,instruction,load(a)))
    for p in sorted(diagnostic.glob("step_*/diagnostic_command.txt")):
        jobs.append(("successful_banana_recovery",p.parent,"original",task_text["pick_place_banana"],load(p.parent/"action.json")))
    with (out/"fixed_frame_predictions.csv").open("w",newline="") as f:
        writer = None
        for job in jobs:
            r = query(job, socket)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=r)
                writer.writeheader()
            writer.writerow(r)
            f.flush()
