"""Run the repository's closed loop with a physical simulation time limit."""

import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "script"))
from run import build_parser, capture, configure_args, run_loop, simulation_session
from client import ModelNoFinalAction


class SimulationTimeReached(Exception):
    pass


class SimulationStalled(Exception):
    pass


def run_with_time_budget(args, scene, client):
    start_tick = scene.tick
    physics_dt = scene.world.get_physics_dt()
    deadline = start_tick + math.ceil(args.max_sim_seconds / physics_dt)
    step, chat = scene.step, client.chat
    last_chat_tick = None
    stalled_replies = 0

    def step_with_limit(count=1):
        remaining = deadline - scene.tick
        if count <= remaining:
            return step(count)
        if remaining > 0:
            step(remaining)
        raise SimulationTimeReached

    def chat_with_limit(*positional, **keyword):
        nonlocal last_chat_tick, stalled_replies
        if scene.tick >= deadline:
            raise SimulationTimeReached
        stalled_replies = stalled_replies + 1 if scene.tick == last_chat_tick else 0
        last_chat_tick = scene.tick
        if args.max_stalled_replies and stalled_replies >= args.max_stalled_replies:
            raise SimulationStalled
        return chat(*positional, **keyword)

    scene.step = step_with_limit
    client.chat = chat_with_limit
    reason = "execution_error"
    try:
        run_loop(args, scene, client)
        reason = "stop_file" if (args.output / "STOP").exists() else "success"
    except SimulationTimeReached:
        reason = "simulation_time_limit"
        capture(scene, args.output / "final")
    except SimulationStalled:
        reason = "simulation_stalled"
        capture(scene, args.output / "final")
    except ModelNoFinalAction as error:
        reason = "model_no_final_action"
        (args.output / "api_usage.json").write_text(json.dumps(client.usage, indent=2) + "\n")
        (args.output / "inference_error.txt").write_text(str(error) + "\n")
        print("INFERENCE STOPPED", str(error), flush=True)
        capture(scene, args.output / "final")
    finally:
        scene.step, client.chat = step, chat
        result = scene.finish()
        if result["success"]:
            reason = "success"
        timing = {
            "termination_reason": reason,
            "success": result["success"],
            "baseline_sim_seconds": args.baseline_sim_seconds,
            "max_sim_seconds": args.max_sim_seconds,
            "physics_dt_s": physics_dt,
            "first_action_tick": start_tick,
            "last_tick": scene.tick,
            "elapsed_sim_seconds": (scene.tick - start_tick) * physics_dt,
            "completed_model_responses": len(list(args.output.glob("step_*/response.txt"))),
        }
        (args.output / "trial_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print("TRIAL TIMING", json.dumps(timing), flush=True)
    return result


def main():
    parser = build_parser()
    parser.add_argument("--max-sim-seconds", type=float, required=True)
    parser.add_argument("--baseline-sim-seconds", type=float)
    parser.add_argument("--max-stalled-replies", type=int, default=0)
    args = parser.parse_args()
    if not math.isfinite(args.max_sim_seconds) or args.max_sim_seconds <= 0:
        parser.error("--max-sim-seconds must be positive and finite")
    if args.baseline_sim_seconds is None:
        args.baseline_sim_seconds = args.max_sim_seconds / 1.5
    if args.max_stalled_replies < 0:
        parser.error("--max-stalled-replies must be nonnegative")
    if args.observe_only:
        parser.error("This runner requires online actions")
    template = configure_args(parser, args)
    if template.system is not None:
        parser.error("This run uses the observation template without a system prompt")
    # The physics clock, rather than the response count, bounds this experiment.
    args.max_task_steps = sys.maxsize
    with simulation_session(
        args,
        template,
        metadata={
            "max_task_steps": None,
            "max_sim_seconds": args.max_sim_seconds,
            "max_stalled_replies": args.max_stalled_replies or None,
            "sim_time_basis": "after_scene_prepare",
            "replayed_steps": 0,
        },
    ) as (scene, client):
        result = run_with_time_budget(args, scene, client)
        print("RESULT", json.dumps(result), flush=True)
        if not result["success"]:
            raise RuntimeError(f"No physical success. See {args.output / 'trial_timing.json'}")


if __name__ == "__main__":
    main()
