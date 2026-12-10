"""Physics controls in the original drawer scene, with ordinary stepping and success checks."""
import json
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "script"))
from run import build_parser, configure_args, execute, simulation_session
from parse_util import parse_vlm_motion

out = Path(__file__).resolve().parent
source = out.parent / "libero_spatial_tcp_frame_136220/tcp/easg_native"
parser = build_parser()
parser.add_argument("--control", choices=["idle", "banana_replay", "drawer_open_grip"], required=True)
args = parser.parse_args()
template = configure_args(parser, args)
with simulation_session(args, template, use_client=False, metadata={"mode": args.control}) as (scene, _):
    initial_tick = scene.tick
    if args.control == "idle":
        orig = json.loads((source / "close_drawer/trial_timing.json").read_text())
        scene.step(orig["last_tick"] - orig["first_tick"])
    else:
        with (args.output / "actions.jsonl").open("w") as log:
            donor = "close_drawer" if args.control == "drawer_open_grip" else "pick_place_banana"
            limit = 27 if donor == "close_drawer" else 40
            for step in range(1, limit + 1):
                path = source / donor / f"step_{step:03d}" / "response.txt"
                command = path.read_text().strip()
                motion = parse_vlm_motion(command)
                if args.control == "drawer_open_grip":
                    motion = replace(motion, gripper=replace(motion.gripper, state=1.0))
                error = None
                try:
                    execute(scene, motion)
                except (ValueError, RuntimeError) as exc:
                    error = str(exc)
                result = scene.evaluate()
                print(json.dumps(dict(step=step, original_command=command, applied_grip=motion.gripper.state, tick=scene.tick, error=error, result=result)), file=log, flush=True)
                if result["success"]:
                    break
    result = scene.finish()
    (args.output / "duration.json").write_text(json.dumps(dict(start_tick=initial_tick, end_tick=scene.tick,
        elapsed_sim_s=(scene.tick-initial_tick)*scene.world.get_physics_dt()), indent=2))
    print("RESULT", result, flush=True)
