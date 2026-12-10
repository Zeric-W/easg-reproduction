"""Hand a verified, lifted banana to the native policy for 24 further closed-loop actions."""
import json
from pathlib import Path
import sys
import time

out = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.cwd()/"script"), str(out.parent/"libero_spatial_tcp_frame_136220/tcp/protocol")]
from run import build_parser, capture, configure_args, execute, run_loop, simulation_session
from replay import load_action_record
from native import install
from camera_ready import wait_for_rgbd

parser = build_parser()
args = parser.parse_args()
template = configure_args(parser,args)
prefix = Path.cwd()/"output/physics_diagnostics/pick_place_banana/regrasp_physics_placement"
with simulation_session(args,template,metadata={"mode":"privileged_grasp_handoff", "prefix":str(prefix)}) as (scene, client):
    wait_for_rgbd(scene,time.monotonic()+120)
    with (args.output/"prefix.jsonl").open("w") as f:
        for number in range(1,25):
            step = prefix/f"step_{number:03d}"
            error = None
            try:
                execute(scene, load_action_record(step/"action.json"))
            except (ValueError,RuntimeError) as exc:
                if not (step/"execution_error.txt").exists():
                    raise
                error = str(exc)
            print(json.dumps(dict(action=number,error=error,result=scene.evaluate())), file=f,flush=True)
    def snapshot():
        sample = scene.telemetry[-1]
        return dict(lift_m=sample["block"][2]-scene.initial_object[2],finger_contact_N=scene.contacts(0),
                    gripper_width_m=sample["gripper_width"], elapsed=sample["time"], result=scene.evaluate())
    state = snapshot()
    (args.output/"handoff_state.json").write_text(json.dumps(state,indent=2))
    if state["lift_m"] <= .06 or min(state["finger_contact_N"]) <= .1:
        raise RuntimeError(f"Physical handoff conditions unmet: {state}")
    install(scene,client,args)
    run_loop(args,scene,client)
    capture(scene,args.output/"final")
    (args.output/"end_state.json").write_text(json.dumps(snapshot(),indent=2))
    scene.finish()
