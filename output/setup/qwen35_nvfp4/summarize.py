"""Summarize finished NVFP4 articulated trials and the single-request benchmarks."""
import json
import re
from pathlib import Path

def read(path):
    return json.loads(path.read_text())

def summarize(root):
    trials=[]
    for p in sorted(root.glob("*/local_*")):
        if not (p/"result.json").is_file() or not (p/"trial_timing.json").is_file(): continue
        timing=read(p/"trial_timing.json")
        if timing["termination_reason"]=="execution_error": continue
        r=read(p/"result.json"); samples=read(p/"telemetry.json"); usage=read(p/"api_usage.json")
        actions=[read(f) for f in sorted(p.glob("step_*/action.json"))]
        laptop=r["task"]=="close_laptop"
        if laptop:
            start=r["initial_joint_deg"]; end=r["final_joint_deg"]; best=min(abs(s["lid_joint_deg"]) for s in samples)
            contact=r["robot_lid_contact_seen"]; unit="deg"
        else:
            start=100*r["initial_opening_m"];end=100*r["final_opening_m"];best=min(abs(s["drawer_opening_m"])*100 for s in samples)
            contact=r["robot_drawer_contact_seen"]; unit="cm"
        log_file=root/(r["task"]+("_vllm_tp1.log" if p.name=="local_vllm_tp1_thinking" else ".log"))
        wall=re.findall(r'\[([0-9.]+)s\] Simulation App Shutting Down',log_file.read_text(errors="replace"))
        tokens=sum(u["usage"]["completion_tokens"] for u in usage)
        decode=sum(u["usage"]["timing"]["decode_tokens"] for u in usage);seconds=sum(u["usage"]["timing"]["decode_s"] for u in usage)
        movement=sum(bool(a["translation"]["distance_cm"] or a["rotation"]["angle_deg"]) for a in actions)
        trials.append(dict(backend=usage[0]["backend"],tensor_parallel_size=1 if p.name=="local_vllm_tp1_thinking" else 2,task=r["task"],success=r["success"],stop=timing["termination_reason"],simulation_s=timing["elapsed_sim_seconds"],
                          wall_s=float(wall[-1]) if wall else None,model_requests=len(usage),parsed_actions=len(actions),
                          nonzero_arm_commands=movement,start=start,end=end,closest=best,units=unit,contact=contact,
                          peak_finger_force_N=r["peak_finger_contact_N"],completed_tokens=tokens,decode_tokens_per_s=decode/seconds if seconds else None,
                          model_request_s=sum(x["seconds"] for x in usage),run=str(p)))
        cfg=read(p/"run_config.json")
        actual=dict(usage[0]["usage"]["decoding"]);actual.pop("seed")
        cfg.update(temperature=actual["temperature"],local_decoding={**actual,"request_seed":"41 + step_index"})
        (p/"run_config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    benches={}
    for p in sorted(root.glob("benchmark*.jsonl")):
        b=[]
        for line in p.read_text().splitlines():
            if not line.strip():continue
            row=json.loads(line)
            if row["phase"].startswith("measured"):
                b.append({"input_tokens":row["usage"]["prompt_tokens"],"output_tokens":row["usage"]["completion_tokens"],**row["usage"]["timing"]})
        benches[p.stem]=b
    dest=root/"articulated_results.json";temp=dest.with_suffix(".tmp")
    temp.write_text(json.dumps({"model":root.name.replace("@","/",1),"batch_size":1,"benchmarks":benches,"finished_trials":trials},indent=2)+"\n");temp.replace(dest)
if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:summarize(Path(name))
