"""Verify sources, matched observations, prefixes and intervention logs against archived records."""
import hashlib
import imageio_ffmpeg
from pathlib import Path
import numpy as np
from analyze import out, native, repo, archive, read, csv_rows
from probe import views
import json

summary=read(out/"summary.json")
sha=hashlib.file_digest((archive/"tcp/adapter/adapter_model.safetensors").open("rb"),"sha256").hexdigest()
assert sha==read(archive/"tcp/checkpoint.json")["sha256"]
changed=[]
for path in (archive/"protocol/shared_source/script").rglob("*"):
    if path.is_file() and path.suffix in {".py",".txt"}:
        local=repo/"script"/path.relative_to(archive/"protocol/shared_source/script")
        if local.read_bytes()!=path.read_bytes():
            changed.append(str(local))
assert not changed
records={}
for a,b in [("drawer_task","banana_task"),("drawer_task_wall480","banana_task_wall480")]:
    pa,pb=out/a,out/b
    def first(p):
        return read(p/"step_001/observation.json")
    oa,ob=first(pa),first(pb)
    assert oa["tcp_world"]==ob["tcp_world"] and oa["gripper_width_m"]==ob["gripper_width_m"]
    assert read(pa/"physics_config.json")==read(pb/"physics_config.json")==read(native/"close_drawer/physics_config.json")
    assert read(pa/"drawer_layout.json")==read(pb/"drawer_layout.json")==read(native/"close_drawer/drawer_layout.json")
    for p,donor in [(pa,"close_drawer"),(pb,"pick_place_banana")]:
        text=next(s for s in (native/donor/"step_001/native_prompt.txt").read_text().splitlines() if s.startswith("Task:"))
        assert all(text in f.read_text().splitlines() for f in p.glob("step_*/native_prompt.txt"))
    first_pair_residual=[float(np.abs(x.astype(float)-y.astype(float)).mean()) for x,y in zip(views(pa/"step_001"),views(pb/"step_001"))]
    records[a]=dict(other=b,same_first_tcp_and_grip=True,first_rgb_mean_abs_diff_external_wrist_0_to_255=first_pair_residual)
for case,donor in [("banana_replay","pick_place_banana"),("drawer_open_grip","close_drawer")]:
    rows=[json.loads(x) for x in (out/case/"actions.jsonl").read_text().splitlines()]
    for i,row in enumerate(rows,1):
        assert row["step"]==i
        assert row["original_command"]==(native/donor/f"step_{i:03d}/response.txt").read_text().strip()
        expected=1.0 if case=="drawer_open_grip" else float(row["original_command"].split("|")[-1])
        assert row["applied_grip"]==expected
    assert rows[-1]["result"]==read(out/case/"result.json")
t0=read(out/"grasp_handoff/handoff_state.json")["elapsed"]
positive=repo/"output/physics_diagnostics/pick_place_banana/regrasp_physics_placement"
ts1=[r for r in read(positive/"telemetry.json") if r["time"]<=t0]
ts2=[r for r in read(out/"grasp_handoff/telemetry.json") if r["time"]<=t0]
assert [r["time"] for r in ts1]==[r["time"] for r in ts2]
max_deviation=max(np.linalg.norm(np.array(a["block"])-b["block"]) for a,b in zip(ts1,ts2))
assert max_deviation<.001
assert [len(csv_rows(out/(f+".csv"))) for f in ["fixed_frame_predictions","libero_grip_probe","input_swap","camera_swap"]]==[233,80,88,44]
assert read(out/"idle/duration.json")["elapsed_sim_s"]==read(native/"close_drawer/trial_timing.json")["elapsed_sim_s"]
movies={}
for row in summary["fresh"]:
    path=out/row["case"]/"execution.mp4"
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(path)
    assert frames>0 and seconds>0
    movies[row["case"]]=dict(decoded_frames=frames,seconds=seconds)
(out/"verification.json").write_text(json.dumps(dict(adapter_sha256=sha, compared_source_files_match=True,
    paired_first_observations=records, same_prefix_samples=len(ts1), max_prefix_object_deviation_m=max_deviation,
    fixed_frame_calls=233+80+88+44, fresh_video_metadata=movies),indent=2))
