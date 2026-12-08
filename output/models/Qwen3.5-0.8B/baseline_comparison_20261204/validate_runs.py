"""Check the integrity of recorded decisions, camera inputs, videos and paired configurations."""
import argparse
import json
from pathlib import Path
import subprocess
from PIL import Image
import numpy as np
import imageio_ffmpeg

from build_tables import HERE, RUNS, read


def validate(mode):
    root=HERE.parent/RUNS[mode]
    baseline=HERE.parent/RUNS["off_1024"]
    config_keys=("task","object","goal_asset","book_occlusion","book_side_grasp_hint","instruction","temperature",
                 "top_p","top_k","presence_penalty","wall_limit_s","physics_config","position_randomization",
                 "chat_connection_mode","chat_recent_turns","image_encoding","image_source_labels","evaluation_version")
    rows=read(root/"summary.json")["trials"]
    assert len({v["case"] for v in rows})==len(rows)==8
    for row in rows:
        p=root/row["case"]
        c=read(p/"run_config.json")
        before=read(baseline/row["case"]/"run_config.json")
        assert all(c.get(k)==before.get(k) for k in config_keys), (row["case"],"config differs")
        assert (p/"prompt_template.txt").read_bytes()==(baseline/row["case"]/"prompt_template.txt").read_bytes()
        r=read(p/"result.json")
        t=read(p/"trial_timing.json")
        usage=read(p/"api_usage.json")
        process=read(p/"process.json")
        assert t["success"]==r["success"]==row["success"] and process["returncode"]==0
        assert c["enable_thinking"] == (mode!="off_1024")
        assert c["max_tokens"]=={"off_1024":1024,"on_1024":1024,"on_12288":12288,"on_wall":180224}[mode]
        assert t["model_responses"]==len(usage)==row["completed_replies"]
        assert t["parsed_actions"]==row["parsed_actions"]==len(list(p.glob("step_*/action.json")))
        assert t["termination_reason"] in ("success","wall_time_limit","model_no_final_action")
        if t["termination_reason"]=="wall_time_limit":
            assert 479.9<=t["elapsed_wall_s"]<482
        else:
            assert t["elapsed_wall_s"]<=480.15
        assert process["process_wall_s_including_shutdown"]>=t["elapsed_wall_s"] and t["success"]==row["success"]
        steps_with_action_text=sum(bool(v.read_text().strip()) for v in p.glob("step_*/response.txt"))
        if mode!="off_1024":
            assert steps_with_action_text==sum(x["usage"]["has_final_text"] for x in usage)
            assert all(x["backend"]=="vllm_bf16_thinking" and x["usage"]["enable_thinking"] for x in usage)
        assert r.get("object_poses_sent_to_vlm") is False and c["api_provider"]=="local"
        imgs=read(p/"step_001/context.json")["current"]["images"]
        assert [Path(im).name for im in imgs]==["external.png","wrist_tcp.png","wrist.png"]
        for cam in ["external.png","wrist.png"]:
            img=Image.open(p/"step_001"/cam).convert("L").resize((128,96))
            assert float(np.asarray(img).std())>5,(mode,row["case"],cam)
        depth=np.load(p/"step_001/depth_m.npy")
        assert ((depth>0)&np.isfinite(depth)).mean()>.1
        assert (p/"final/external.png").exists()
        if mode=="on_wall":
            progress=[read(f) for f in p.glob("step_*/generation_progress.json")]
            assert progress and any(g["observed_token_ids"]>0 for g in progress)
            assert row["total_observed_tokens"]>=row["generated_tokens"]
        video=p/"execution.mp4"
        proc=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-xerror","-i",str(video),"-f","null","-"],capture_output=True,timeout=100)
        assert proc.returncode==0,(mode,row["case"],proc.stderr[-300:])
    print(mode,"8 trials verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes",nargs="*",default=list(RUNS),choices=tuple(RUNS))
    for key in p.parse_args().modes:
        validate(key)
