"""Build the paired task tables from validated trial files in sibling experiment directories."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RUNS = {"off_1024": "isaac_wall480_20261204",
        "on_1024": "isaac_wall480_thinking_20261204",
         "on_12288": "isaac_wall480_thinking_12288_20261204",
        "on_wall": "isaac_wall480_thinking_wallfirst_20261204"}


def read(p):
    return json.loads(p.read_text())


def write_table(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def collect():
    experiments={}
    all_trials=[]
    comparisons={}
    for key,folder in RUNS.items():
        base=HERE.parent/folder
        entry=read(base/"summary.json")
        config=entry["settings"]
        rows=[]
        latencies=[]
        for case in entry["trials"]:
            task=case["case"]
            p=base/task
            usage=read(p/"api_usage.json")
            final_text=sum(bool(f.read_text().strip()) for f in p.glob("step_*/response.txt"))
            reasoning=sum((u["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens",0) for u in usage)
            latencies.extend(u["seconds"] for u in usage)
            model_tokens=sum(u["usage"]["completion_tokens"] for u in usage)
            reached_length=sum(u["usage"].get("finish_reason")=="length" for u in usage)
            if key=="off_1024":  # Original recorder omitted finish flags; no response approached the cap.
                assert all(u["usage"]["completion_tokens"] < 1024 for u in usage)
            value=dict(mode=key,case=task,task=case["task"],model=config["model"],adapter="",
                       enable_thinking=config["thinking"],max_new_tokens=config["max_new_tokens"],
                       wall_limit_s=config["wall_limit_s"],success=case["success"],stop=case["stop"],
                       submitted_steps=case["asked_steps"],completed_requests=len(usage),
                       partial_streams=case.get("incomplete_streams"),with_final_text=final_text,valid_actions=case["parsed_actions"],
                       completed_control_targets=case["completed_control_targets"],nonzero_arm_commands=case["nonzero_arm_commands"],
                       partially_or_fully_close_commands=case["partly_or_fully_close_commands"],
                       generated_tokens=model_tokens,reasoning_tokens=reasoning,responses_at_length_limit=reached_length,
                       incomplete_observed_tokens=case.get("incomplete_observed_tokens"),
                       incomplete_reasoning_chars=case.get("incomplete_reasoning_chars"),
                       incomplete_final_chars=case.get("incomplete_final_chars"),
                       total_observed_tokens=case.get("total_observed_tokens",model_tokens),
                       wall_s=round(case["elapsed_wall_s"],4),simulation_s=round(case["simulation_s"],4),
                       startup_s=round(case["startup_s"],4),process_s=round(case["process_wall_s"],4),
                       model_median_request_s=case["model_request_median_s"],model_sum_s=case["model_request_sum_s"],
                       max_lift_cm=case.get("max_lift_cm"),plate_percent=case.get("plate_percent"),
                       max_hold_s=case.get("longest_hold_s"),switch_step=case.get("switch_step"),
                       first_banana_lift_gate=case.get("crossed_banana_lift_gate"),actual_book_prompts=case.get("book_task_prompts"),
                       side_hint_prompts=case.get("book_side_hint_prompts"),drawer_final_cm=case.get("final_cm"),
                       drawer_closest_cm=case.get("closest_cm"),laptop_final_deg=case.get("final_deg"),
                       laptop_closest_deg=case.get("closest_deg"),contact=case.get("contact"),
                       peak_fingertip_N=case.get("peak_force_N"),tcp_excursion_cm=case.get("tcp_max_displacement_cm"),
                       errors=json.dumps(case["execution_errors"],ensure_ascii=False),
                       raw_dir=f"../{folder}/{task}",result=f"../{folder}/{task}/result.json",
                       timing=f"../{folder}/{task}/trial_timing.json",video=f"../{folder}/{task}/execution.mp4")
            rows.append(value)
            pair=comparisons.setdefault(task,dict(case=task,task=case["task"]))
            for col in ("success","completed_requests","with_final_text","valid_actions","simulation_s","wall_s",
                        "stop","reasoning_tokens","total_observed_tokens","max_lift_cm","drawer_final_cm","laptop_final_deg","switch_step"):
                pair[f"{key}_{col}"]=value[col]
        all_trials.extend(rows)
        experiments[key]=dict(relative_path=f"../{folder}",settings=config,num_trials=len(rows),
                              num_success=sum(r["success"] for r in rows),
                              requests=sum(r["completed_requests"] for r in rows),
                              final_text=sum(r["with_final_text"] for r in rows),
                              actions=sum(r["valid_actions"] for r in rows),
                              submitted=sum(r["submitted_steps"] for r in rows),
                              incomplete_observed_tokens=sum(r["incomplete_observed_tokens"] or 0 for r in rows),
                              total_observed_tokens=sum(r["total_observed_tokens"] for r in rows),
                              generated_tokens=sum(r["generated_tokens"] for r in rows),
                              reasoning_tokens=sum(r["reasoning_tokens"] for r in rows),
                              request_latency_median_s=median(latencies) if latencies else None)
    assert len(all_trials)==8*len(RUNS) and len(comparisons)==8
    write_table(HERE/"trials.csv",all_trials)
    write_table(HERE/"by_task.csv",list(comparisons.values()))
    (HERE/"experiments.json").write_text(json.dumps(dict(runs=experiments,trial_count=len(all_trials),
                 completed_utc=datetime.now(timezone.utc).isoformat(),scope="EASG, base weights only, no LIBERO adapter"),
                 ensure_ascii=False,indent=2)+"\n")
    return all_trials


if __name__=="__main__":
    collect()
