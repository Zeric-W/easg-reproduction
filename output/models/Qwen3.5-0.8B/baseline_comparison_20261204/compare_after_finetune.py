"""Compare a future eight-case EASG rollout to a saved baseline with matching decoding."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path,help="Directory containing one subdirectory per EASG case")
    parser.add_argument("--baseline",required=True,choices=("off_1024","on_1024","on_12288","on_wall"))
    parser.add_argument("--output",type=Path,help="New CSV path. Default writes to standard output")
    args=parser.parse_args()
    base_dir=Path(__file__).resolve().parent
    protocol=read(base_dir/"experiments.json")
    base_root=(base_dir/protocol["runs"][args.baseline]["relative_path"]).resolve()
    keys=("task","object","goal_asset","book_occlusion","book_side_grasp_hint","instruction",
          "enable_thinking","max_tokens","temperature","top_p","top_k","presence_penalty",
          "wall_limit_s","physics_config","position_randomization","chat_connection_mode",
          "chat_recent_turns","image_encoding","image_source_labels","evaluation_version")
    rows=[]
    for previous in read(base_root/"summary.json")["trials"]:
        case=previous["case"]
        before=base_root/case
        p=args.candidate/case
        rt=read(p/"trial_timing.json")
        result=read(p/"result.json")
        config=read(p/"run_config.json")
        old_config=read(before/"run_config.json")
        changed=[key for key in keys if config.get(key)!=old_config.get(key)]
        for name in ("prompt_template.txt","system_prompt.txt"):
            a,b=before/name,p/name
            if a.exists()!=b.exists() or (a.exists() and hashlib.sha256(a.read_bytes()).digest()!=hashlib.sha256(b.read_bytes()).digest()):
                changed.append(name)
        a=len(list(p.glob("step_*/action.json")))
        usage=read(p/"api_usage.json")
        n=len(usage)
        partial=[read(f) for f in p.glob("step_*/generation_progress.json")
                 if int(f.parent.name.split("_")[1])>n]
        candidate_observed=sum(v["usage"]["completion_tokens"] for v in usage)+sum(v["observed_token_ids"] for v in partial)
        old_n=previous["completed_replies"]
        old_a=previous["parsed_actions"]
        lift=100*result["max_lift_m"] if "max_lift_m" in result else None
        value=dict(case=case,task=previous["task"],baseline=args.baseline,
                   protocol_differences="|".join(changed),before_success=previous["success"],after_success=result["success"],
                   before_valid=old_a,after_valid=a,before_replies=old_n,after_replies=n,
                   before_submitted=previous["asked_steps"],after_submitted=len(list(p.glob("step_*/context.json"))),
                   before_observed_tokens=previous.get("total_observed_tokens",previous["generated_tokens"]),
                   after_observed_tokens=candidate_observed,
                   valid_rate_change_pp=round(100*(a/n-old_a/old_n),3) if old_n and n else None,
                   before_wall_s=previous["elapsed_wall_s"],after_wall_s=rt["elapsed_wall_s"],
                   before_sim_s=previous["simulation_s"],after_sim_s=rt["elapsed_sim_s"],
                   before_lift_cm=previous.get("max_lift_cm"),after_lift_cm=lift,
                   before_drawer_cm=previous.get("final_cm"),after_drawer_cm=100*result["final_opening_m"] if "final_opening_m" in result else None,
                   before_lid_deg=previous.get("final_deg"),after_lid_deg=result.get("final_joint_deg"),
                   before_switch=previous.get("switch_step"),after_switch=(result.get("task_switch") or {}).get("first_new_prompt_step"),
                   before_stop=previous["stop"],after_stop=rt["termination_reason"])
        rows.append(value)
    def write(f):
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if args.output:
        with args.output.open("x",encoding="utf-8-sig",newline="") as f:
            write(f)
    else:
        write(sys.stdout)


if __name__=="__main__":
    main()
