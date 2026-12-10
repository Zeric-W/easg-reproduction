"""Summarize the original TCP runs, frozen-frame interventions and fresh physics runs."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[3]
archive = out.parent/"libero_spatial_tcp_frame_136220"
native = archive/"tcp/easg_native"

def read(path):
    return json.loads(path.read_text())

def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def save_csv(path, rows):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
        w.writeheader()
        w.writerows(rows)

def inspect_trial(folder):
    result = read(folder/"result.json")
    t = read(folder/"telemetry.json")
    assert t and all(b["time"]>a["time"] for a,b in zip(t,t[1:]))
    files = sorted(folder.glob("step_*/action.json"))
    actions = [read(f) for f in files]
    grip = [a["gripper"]["state"] for a in actions]
    errors = {p.parent.name:p.read_text().split(":")[0] for p in folder.glob("step_*/execution_error.txt")}
    forces = np.array([r["finger_contact_N"] for r in t])
    times = np.array([r["time"]-t[0]["time"] for r in t])
    single = np.max(forces,axis=1)>.1
    double = np.min(forces,axis=1)>.1
    timing = read(folder/"trial_timing.json") if (folder/"trial_timing.json").exists() else {}
    duration = read(folder/"duration.json") if (folder/"duration.json").exists() else {}
    replay = [json.loads(line) for line in (folder/"actions.jsonl").read_text().splitlines()] if (folder/"actions.jsonl").exists() else []
    r = dict(case=folder.name, success=result["success"], sim_s=timing.get("elapsed_sim_s",duration.get("elapsed_sim_s")),
             wall_s=timing.get("elapsed_wall_s"), termination_reason=timing.get("termination_reason"),
             parsed=len(files), complete=len(list(folder.glob("step_*/target_hand_world.json"))), execution_errors=len(errors),
             errors_by_type=json.dumps(Counter(errors.values())), close_cmds=sum(g<=.5 for g in grip),
             close_with_error=sum(g<=.5 and f.parent.name in errors for f,g in zip(files,grip)),
             replayed=len(replay), replay_control_errors=sum(a["error"] is not None for a in replay),
             replay_grip_closed=sum(a["applied_grip"]<=.5 for a in replay), samples=len(t), any_contact_samples=int(single.sum()), bilateral_samples=int(double.sum()),
             first_contact_s=times[single][0] if single.any() else None)
    if "block" in t[0]:
        obj = np.array([v["block"] for v in t])
        tcp = np.array([v["tcp"] for v in t])
        r.update(min_tcp_to_object_center_cm=100*np.linalg.norm(obj-tcp,axis=1).min(),
                 max_lift_cm=100*result["max_lift_m"],max_held_s=result.get("longest_hold_s"),
                 goal_error_cm=100*result["goal_error_m"] if "goal_error_m" in result else None,
                 switch_step=(result.get("task_switch") or {}).get("first_new_prompt_step"))
    if "drawer_opening_m" in t[0]:
        opening = np.array([v["drawer_opening_m"] for v in t])*100
        within = abs(opening)<=.5
        r.update(start_opening_cm=100*result["initial_opening_m"],final_opening_cm=100*result["final_opening_m"],
                 min_abs_opening_cm=abs(opening).min(),first_contact_opening_cm=opening[single][0] if single.any() else None,
                 first_within_5mm_s=times[within][0] if within.any() else None, closed_stable_s=result["closed_stable_seconds"])
    if "final_joint_deg" in result:
        r.update(lid_start_deg=result["initial_joint_deg"],lid_end_deg=result["final_joint_deg"])
    return r

def translate(row):
    return np.array([float(row[f"tcp_d{k}_cm"]) for k in "xyz"])

def comparisons():
    fixed=csv_rows(out/"fixed_frame_predictions.csv")
    results={}
    for case in ["pick_place_banana","close_drawer"]:
        by_step=defaultdict(dict)
        for r in fixed:
            if r["case"] == case:
                by_step[r["step"]][r["variant"]]=r
        stats={}
        for variant in ["repeat_original","swapped_instruction"]:
            a,b=zip(*[(r["original"],r[variant]) for r in by_step.values()])
            pairs=list(zip(map(translate,a),map(translate,b)))
            cos=[x@y/np.linalg.norm(x)/np.linalg.norm(y) for x,y in pairs if np.linalg.norm(x)*np.linalg.norm(y)>0]
            stats[variant]=dict(n=len(a),exact=sum(x["prediction"]==y["prediction"] for x,y in zip(a,b)),
                same_grip=sum(x["predicted_grip"]==y["predicted_grip"] for x,y in zip(a,b)),
                median_translation_difference_cm=float(np.median([np.linalg.norm(x-y) for x,y in pairs])),
                nonzero_pairs=len(cos), median_translation_cosine=float(np.median(cos)),
                fresh_original_equals_archive=sum(x["prediction"]==x["archived_prediction"] for x in a))
        results[case]=stats
    recovery=[r for r in fixed if r["case"]=="successful_banana_recovery"]
    closed=[r for r in recovery if r["ref_grip"]=="0.0"]
    results["successful_banana_recovery"]=dict(frames=len(recovery),require_closed=len(closed),
        predicted_closed=sum(float(r["predicted_grip"])<=.5 for r in closed), predicted_down=sum(float(r["world_dz_cm"])<0 for r in closed),
        lift_predicted_world_z_cm=[float(r["world_dz_cm"]) for r in recovery if r["phase"]=="test a 10 cm lift"],
        carry_ref_cosines=[float(r["ref_translation_cosine"]) for r in recovery if r["phase"].startswith("carry")])
    groups=defaultdict(list)
    for r in csv_rows(out/"libero_grip_probe.csv"):
        groups[r["stage"]].append(r["expected_grip"]==r["predicted_grip"])
    results["libero_training_reference"]={phase:dict(n=len(v),correct=sum(v)) for phase,v in groups.items()}
    for filename,keys in [("input_swap",["images","state","instruction"]),("camera_swap",["external","wrist"])]:
        groups=defaultdict(list)
        for row in csv_rows(out/(filename+".csv")):
            groups["".join(row[k] for k in keys)].append(float(row["requested_grip"])<=.5)
        results[filename]={k:dict(n=len(v),closed=sum(v)) for k,v in sorted(groups.items())}
    return results

def main():
    original=[inspect_trial(p.parent) for p in sorted(native.glob("*/result.json"))]
    assert len(original)==8
    save_csv(out/"original_trials.csv",original)
    probes=comparisons()
    (out/"fixed_frame_summary.json").write_text(json.dumps(probes,indent=2))
    if "--original-only" in sys.argv:
        return
    fresh=[inspect_trial(out/condition) for condition in ["drawer_task","banana_task","drawer_task_wall480",
           "banana_task_wall480","idle","drawer_open_grip","banana_replay","grasp_handoff"]]
    save_csv(out/"fresh_trials.csv",fresh)
    handoff=read(out/"grasp_handoff/handoff_state.json")
    hand_end=read(out/"grasp_handoff/end_state.json")
    timeline=read(out/"grasp_handoff/telemetry.json")
    after=[r for r in timeline if r["time"]>=handoff["elapsed"]]
    origin=handoff["result"]["initial_block_position"][2]
    start_time=handoff["elapsed"]
    grip_losses=[r for r in after if min(r["finger_contact_N"])<=.1]
    on_table=[r for r in after if r["block"][2]-origin<.015]
    handoff_stats=dict(lift_cm=100*handoff["lift_m"], start_force_N=handoff["finger_contact_N"],
        final_lift_cm=100*hand_end["lift_m"], final_goal_error_cm=100*hand_end["result"]["goal_error_m"],
        first_loss_bilateral_s=grip_losses[0]["time"]-start_time if grip_losses else None,
        first_below_1p5cm_s=on_table[0]["time"]-start_time if on_table else None,
        first_action=read(out/"grasp_handoff/step_001/native_prediction.json")["prediction"])
    (out/"summary.json").write_text(json.dumps(dict(original=original, fresh=fresh, probes=probes, handoff=handoff_stats),indent=2))

if __name__=="__main__":
    main()
