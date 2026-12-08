"""Summarize measured timings, physical outcomes and action failures of the eight trials."""
import csv
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys

NAMES = {
    "pick_place_banana": "普通香蕉入盘",
    "occluded_banana_place": "遮挡香蕉入盘",
    "occluded_banana_switch_book_side_hint": "遮挡香蕉，切换抓书，有侧抓提示",
    "occluded_banana_switch_book": "遮挡香蕉，切换抓书，无侧抓提示",
    "close_drawer": "关抽屉",
    "close_laptop": "关笔记本电脑",
    "grasp_cucumber": "抓黄瓜",
    "grasp_cube": "抓方块",
}


def read(path):
    return json.loads(path.read_text())


def error_type(message):
    if message.startswith("IK failed"):
        return "IK failed"
    if message.startswith("Joint target not reached"):
        return "Joint target not reached"
    if message.startswith("Requested "):
        return "motion limit"
    if message.startswith("Model response"):
        return "malformed response"
    return message.split("\n", 1)[0].split(":", 1)[0]


def summarize(root):
    rows = []
    for case, title in NAMES.items():
        p = root / case
        t = read(p / "trial_timing.json")
        result = read(p / "result.json")
        process = read(p / "process.json")
        traces = read(p / "telemetry.json")
        usage = read(p / "api_usage.json")
        steps = sorted(p.glob("step_*"))
        actions = [read(s / "action.json") for s in steps if (s / "action.json").exists()]
        errors = Counter(error_type(f.read_text().strip()) for f in p.glob("step_*/execution_error.txt"))
        nominal = sum(1 for a in actions if not a["task_state"] and
                      (a["translation"]["distance_cm"] or a["rotation"]["angle_deg"]))
        latencies = [entry["seconds"] for entry in usage]
        tokens = sum(entry["usage"]["completion_tokens"] for entry in usage)
        records = [entry["usage"] for entry in usage]
        texts = sum(bool(f.read_text().strip()) for f in p.glob("step_*/response.txt"))
        gate = result.get("banana_grasped_lift_above_6cm")
        row = dict(case=case, task=title, success=result["success"], stop=t["termination_reason"],
                   elapsed_wall_s=t["elapsed_wall_s"], startup_s=t["startup_s"], simulation_s=t["elapsed_sim_s"],
                   process_wall_s=process["process_wall_s_including_shutdown"], dispatch_lag_s=t["deadline_dispatch_lag_s"],
                   completed_replies=len(usage), parsed_actions=len(actions), nonzero_arm_commands=nominal,
                   completed_control_targets=len(list(p.glob("step_*/target_hand_world.json"))),
                   open_gripper_commands=sum(a["task_state"] == 0 and a["gripper"]["state"] == 1 for a in actions),
                   partly_or_fully_close_commands=sum(a["task_state"] == 0 and a["gripper"]["state"] < 1 for a in actions),
                   zero_state_1cm_minus60deg_open=sum(a["task_state"] == 0 and a["gripper"]["state"] == 1
                        and a["translation"]["distance_cm"] == 1 and a["rotation"]["angle_deg"] == -60
                        for a in actions),
                   asked_steps=sum((s/"context.json").exists() for s in steps),
                   execution_errors=dict(errors.most_common()), generated_tokens=tokens,
                   replies_with_final_text=texts, replies_without_final_text=len(usage)-texts,
                   responses_at_token_cap=sum(u.get("finish_reason")=="length" for u in records),
                   reasoning_tokens=sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) for u in records),
                   responses_with_reasoning=sum(u.get("reasoning_chars",0)>0 for u in records),
                   model_request_sum_s=sum(latencies), model_request_median_s=median(latencies) if latencies else None,
                   max_lift_cm=100*result["max_lift_m"] if "max_lift_m" in result else None,
                   finger_contact_while_lifted=result.get("bilateral_contact_while_lifted"),
                   plate_percent=100*result["plate_inside_vertex_fraction"] if "plate_inside_vertex_fraction" in result else None,
                   crossed_banana_lift_gate=bool(gate) if "banana_grasped_lift_above_6cm" in result else None,
                   switch_step=(result.get("task_switch") or {}).get("first_new_prompt_step"),
                   longest_hold_s=result.get("longest_hold_s"), tcp_max_displacement_cm=None)
        progress = [(int(s.name.split("_")[1]), read(s/"generation_progress.json"))
                    for s in steps if (s/"generation_progress.json").exists()]
        inflight = [v for i,v in progress if i>len(usage)]
        observed = sum(v["observed_token_ids"] for v in inflight)
        row.update(incomplete_observed_tokens=observed,
                   total_observed_tokens=tokens+observed,
                   incomplete_reasoning_chars=sum(v["reasoning_chars"] for v in inflight),
                   incomplete_final_chars=sum(v["final_chars"] for v in inflight),
                   incomplete_streams=len(inflight), completed_reasoning_tokens=row["reasoning_tokens"])
        if traces and traces[0].get("tcp") is not None:
            ref=traces[0]["tcp"]
            row["tcp_max_displacement_cm"]=100*max(math.dist(s["tcp"],ref) for s in traces)
        if "switch_book" in case:
            prompts = [f.read_text() for f in p.glob("step_*/prompt.txt")]
            row["book_task_prompts"] = sum("The task has changed." in prompt for prompt in prompts)
            row["book_side_hint_prompts"] = sum("pinching an exposed edge" in prompt for prompt in prompts)
        if case=="close_laptop":
            row.update(initial_deg=result["initial_joint_deg"], final_deg=result["final_joint_deg"],
                       closest_deg=min(abs(v["lid_joint_deg"]) for v in traces), contact=result["robot_lid_contact_seen"],
                       peak_force_N=result["peak_finger_contact_N"], hand_clear=result["hand_clear"])
        if case=="close_drawer":
            row.update(initial_cm=100*result["initial_opening_m"], final_cm=100*result["final_opening_m"],
                       closest_cm=100*min(abs(v["drawer_opening_m"]) for v in traces),
                       contact=result["robot_drawer_contact_seen"], peak_force_N=result["peak_finger_contact_N"])
        row["video"] = str(Path(case) / "execution.mp4")
        row["physical_result"] = str(Path(case) / "result.json")
        row["timing_file"] = str(Path(case) / "trial_timing.json")
        rows.append(row)
    first = read(root / next(iter(NAMES)) / "run_config.json")
    engine = read(root / "engine.json") if (root / "engine.json").exists() else {}
    settings = dict(model=first["model"], checkpoint="output/setup/Qwen3.5-0.8B",
                    adapter=None, backend="vLLM 0.34.0", dtype="BF16", thinking=first["enable_thinking"], inference_gpu=engine.get("inference_gpu",4),
                    gpu_model="RTX 5090", temperature=0.7,top_p=0.8,top_k=20,presence_penalty=1.5,
                    max_new_tokens=first["max_tokens"], model_request_seed="41 + step_index",
                    shared_warm_engine=True,max_simultaneous_trials=engine.get("max_simultaneous_trials",4), fresh_scene=True,
                    wall_limit_s=480, wall_origin="immediately before starting each Isaac process",
                    cleanup_included_in_process_wall_only=True, simulation_time_limit_s=None,
                    parsed_actions_definition="action.json exists after both format parsing and motion-limit validation",
                    physical_measurement="Isaac rigid-body poses and fingertip contact forces")
    (root/"summary.json").write_text(json.dumps(dict(settings=settings,trials=rows),ensure_ascii=False,indent=2)+"\n")
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (root/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else
                        (round(v,4) if isinstance(v,float) else v) for k,v in row.items()})
    return rows


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
