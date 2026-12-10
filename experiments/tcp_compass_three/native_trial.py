"""Run a closed-loop EASG trial against a monotonic wall-clock deadline."""
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path.cwd() / "script"))
from run import build_parser, capture, configure_args, run_loop, simulation_session
from client import ModelNoFinalAction


class WallLimit(BaseException):
    """Interrupt even when the model client is blocked waiting for a response."""


def at_deadline(*_):
    raise WallLimit()


def main():
    process_start = float(os.environ["EASG_TRIAL_START_MONOTONIC"])
    parser = build_parser()
    parser.add_argument("--wall-seconds", type=float, required=True)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()
    if args.wall_seconds <= 0:
        parser.error("--wall-seconds must be positive")
    deadline = process_start + args.wall_seconds
    template = configure_args(parser, args)
    meta = {
        "wall_limit_s": args.wall_seconds, "wall_clock_origin": "before launching the Isaac process",
        "checkpoint_step":int(os.environ.get("EASG_CHECKPOINT_STEP", "136220")), "adapter_sha256":os.environ["EASG_ADAPTER_SHA256"], "model_dtype": "bfloat16", "engine": "vLLM 0.34.0", "enable_thinking": args.thinking,
        "temperature": 0, "top_p": 1, "top_k": None, "presence_penalty": 0,
        "max_task_steps": None,
    }
    with simulation_session(args, template, metadata=meta) as (scene, client):
        from native import install
        install(scene,client,args)
        from camera_ready import wait_for_rgbd
        wait_for_rgbd(scene,deadline)
        first_tick = scene.tick
        ready = time.monotonic()
        step = scene.step
        def checked_step(count=1):
            for _ in range(count):
                if time.monotonic() >= deadline:
                    at_deadline()
                step()
        scene.step = checked_step
        chat = client.chat
        def checked_chat(*args, **kwargs):
            if time.monotonic() >= deadline:
                at_deadline()
            reply = chat(*args, **kwargs)
            if time.monotonic() >= deadline:
                at_deadline()
            return reply
        client.chat = checked_chat
        old_alarm = signal.signal(signal.SIGALRM, at_deadline)
        try:
            if ready >= deadline:
                at_deadline()
            signal.setitimer(signal.ITIMER_REAL, max(0.000001, deadline - time.monotonic()), 0.25)
            run_loop(args, scene, client)
            reason = "success" if scene.evaluate()["success"] else "loop_exit"
        except WallLimit:
            reason = "wall_time_limit"
        except ModelNoFinalAction:
            reason = "model_no_final_action"
        except RuntimeError as error:
            if time.monotonic() < deadline or "Isaac trial reached its wall deadline" not in str(error):
                raise
            reason = "wall_time_limit"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            stopped = time.monotonic()
            signal.signal(signal.SIGALRM, old_alarm)
            scene.step = step
            client.chat = chat
        # Rendering and saving below do not advance physics or submit model actions.
        if reason != "success":
            capture(scene, args.output / "final")
        result = scene.finish()
        (args.output / "api_usage.json").write_text(json.dumps(client.usage, indent=2))
        timing = {
            "success": result["success"], "termination_reason": reason,
            "wall_time_limit_s": args.wall_seconds,
            "elapsed_wall_s": stopped - process_start, "startup_s": ready - process_start,
            "active_loop_wall_s": stopped - ready,
            "deadline_dispatch_lag_s": max(0, stopped - deadline),
            "first_tick": first_tick, "last_tick": scene.tick,
            "elapsed_sim_s": (scene.tick - first_tick) * scene.world.get_physics_dt(),
            "model_responses": len(client.usage),
            "parsed_actions": len(list(args.output.glob("step_*/action.json"))),
            "saving_wall_s": time.monotonic() - stopped,
        }
        (args.output / "trial_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print("TRIAL", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
