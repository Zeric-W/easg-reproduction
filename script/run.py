"""Closed-loop VLMasAM on EASG. No scripted grasp trajectory or object-pose oracle."""

import json
from contextlib import contextmanager
from pathlib import Path
from settings import add_position_arguments, position_config_from_args
from output_paths import default_run_directory
from simulation import arguments, start_app
from settings import config_from_args
from client import (
    CHAT_CONNECTION_MODES,
    VisionClient,
    DEFAULT_BASE_URLS,
    DEFAULT_MODELS,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_IMAGE_ENCODING,
    DEFAULT_RECENT_TURNS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
)
from parse_util import parse_vlm_motion, motion_to_dict
from motion import (
    TCP_FRAME,
    build_target_pose,
    validate_motion_limits,
    paper_to_hand_motion,
)
from observation import capture
from process_prompt import PROMPT_PATH, load_prompt
from construct_scene.base import TCP_OFFSET
from construct_scene.assets import OBJECTS
from construct_scene.pick_place import TARGET_NAMES, make_target


def prompt_for(scene, info, instruction):
    return scene.prompt_template.render(info, instruction)


def execute(scene, motion):
    from isaacsim.core.utils.rotations import rot_matrix_to_quat

    config = scene.config
    validate_motion_limits(motion, config.max_translation_cm, config.max_rotation_deg)
    target = build_target_pose(
        scene.hand_matrix(), paper_to_hand_motion(motion), tcp_z_offset_m=TCP_OFFSET
    )
    width = motion.gripper.state * scene.config.gripper_max_width_m
    # Uniform action order: move/rotate first, then set the gripper opening.
    if motion.translation.distance_cm or motion.rotation.angle_deg:
        scene.controller.move_pose(
            target[:3, 3],
            rot_matrix_to_quat(target[:3, :3]),
            duration=config.action_duration_s,
        )
    scene.controller.gripper(width)
    scene.step_seconds(config.action_settle_s)
    return target


def build_parser():
    parser = arguments(__doc__)
    parser.add_argument(
        "--task", choices=["pick_place", "grasp", "close_laptop", "close_drawer"], default="pick_place"
    )
    parser.add_argument(
        "--object",
        choices=tuple(OBJECTS),
        default="banana",
        help="Object for pick_place or grasp (default banana)",
    )
    parser.add_argument(
        "--target",
        choices=TARGET_NAMES,
        default=None,
        help="Placement target; default plate_white; pick_place only",
    )
    parser.add_argument(
        "--instruction",
        help="Override the language instruction; evaluation remains task-specific",
    )
    parser.add_argument(
        "--book-occlusion",
        choices=["place-banana", "switch-to-book"],
        help="Partially cover the banana with the original book, optionally switching tasks after a 6 cm grasped lift",
    )
    parser.add_argument(
        "--book-side-grasp-hint",
        action="store_true",
        help="After switching to the book task, suggest pinching the book from the side",
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        help="Optional fixed policy sent once before conversation history",
    )
    parser.add_argument(
        "--label-images",
        action="store_true",
        help="Attach source step and camera names to each image without changing pixels",
    )
    parser.add_argument(
        "--prompt-template",
        type=Path,
        default=PROMPT_PATH,
        help="Prompt template to snapshot for this run",
    )
    parser.add_argument("--provider", choices=tuple(DEFAULT_MODELS), default="openrouter")
    parser.add_argument(
        "--local-socket", type=Path, help="Unix socket of the local Transformers inference worker"
    )
    parser.add_argument("--model", help="Override the provider's default model")
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        default=DEFAULT_REASONING_EFFORT,
        help="Default xhigh; must be supported by the model",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Response budget including reasoning; default 4096",
    )
    parser.add_argument("--base-url", help="Override the selected provider's API base URL")
    parser.add_argument(
        "--keys-file",
        type=Path,
        help="Optional private JSON list containing exactly one API key, never copied into output",
    )
    parser.add_argument(
        "--image-encoding",
        choices=["png", "jpeg"],
        default=DEFAULT_IMAGE_ENCODING,
        help="JPEG quality 90 at original resolution avoids the provider image-size cap for full history",
    )
    parser.add_argument("--max-task-steps", type=int, default=65)
    parser.add_argument(
        "--chat-connection-mode",
        choices=CHAT_CONNECTION_MODES,
        default="continuous",
        help="separate: current step only; continuous: all history; first-recent: first plus latest N turns, with images",
    )
    parser.add_argument(
        "--chat-recent-turns",
        type=int,
        default=DEFAULT_RECENT_TURNS,
        help="Recent completed turns for first-recent (default 2; at least 1)",
    )
    parser.add_argument("--observe-only", action="store_true")
    add_position_arguments(parser)
    return parser


def configure_args(parser, args):
    if args.model is None:
        args.model = DEFAULT_MODELS[args.provider]
    if args.provider == "local":
        if args.base_url is not None or args.keys_file is not None:
            parser.error("--provider local uses a Unix socket and does not accept an API URL or key")
        if args.local_socket is None and not (args.observe_only or getattr(args, "replay_only", False)):
            parser.error("--provider local requires --local-socket")
    elif args.local_socket is not None:
        parser.error("--local-socket requires --provider local")
    elif args.base_url is None:
        args.base_url = DEFAULT_BASE_URLS[args.provider]
    if args.task != "pick_place" and args.target is not None:
        parser.error("--target is only supported by pick_place")
    if args.task == "pick_place" and args.target is None:
        args.target = "plate_white"
    args.scene_config = config_from_args(parser, args)
    args.position_config = position_config_from_args(parser, args)
    if args.position_config is not None and args.task != "pick_place":
        parser.error(
            "position randomization requires a pick/place object and goal"
        )
    if args.book_occlusion and (
        args.task != "pick_place" or args.object != "banana" or args.position_config is not None
    ):
        parser.error("--book-occlusion requires pick_place with the banana at its fixed initial position")
    if args.book_side_grasp_hint and args.book_occlusion != "switch-to-book":
        parser.error("--book-side-grasp-hint requires --book-occlusion switch-to-book")
    try:
        template = load_prompt(
            args.prompt_template, args.scene_config, system_path=args.system_prompt
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.label_images = args.label_images or template.system is not None
    if args.chat_recent_turns < 1:
        parser.error("--chat-recent-turns must be at least 1")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if args.instruction is None:
        if args.task == "close_laptop":
            args.instruction = "Close the laptop lid completely, then withdraw the robot hand."
        elif args.task == "close_drawer":
            args.instruction = "Push the drawer closed."
        elif args.task == "grasp":
            args.instruction = (
                f"Grasp the {args.object} with both fingers, lift it more than 6 cm above "
                "its starting position, and keep holding it there for at least half a second."
            )
        else:
            args.instruction = make_target(args.target).describe_instruction(args.object)
    return template


def output_task(args):
    if args.task == "grasp":
        return f"grasp_{args.object}"
    if args.task != "pick_place":
        return args.task
    task = f"pick_place_{args.object}"
    if args.book_occlusion == "place-banana":
        task = "occluded_banana_place"
    elif args.book_occlusion == "switch-to-book":
        task = "occluded_banana_switch_book"
        if args.book_side_grasp_hint:
            task += "_side_hint"
    if args.target != "plate_white":
        task += f"_to_{args.target}"
    return task


def create_task_scene(app, assets, args, **scene_options):
    if args.task == "close_drawer":
        from construct_scene.drawer import DrawerScene

        return DrawerScene(app, assets, **scene_options)
    if args.task == "close_laptop":
        from construct_scene.laptop import LaptopScene

        return LaptopScene(app, assets, **scene_options)
    if args.book_occlusion:
        from construct_scene.occluded_banana import OccludedBananaScene

        return OccludedBananaScene(
            app,
            assets,
            placement_target=make_target(args.target),
            switch_to_book=args.book_occlusion == "switch-to-book",
            book_side_grasp_hint=args.book_side_grasp_hint,
            **scene_options,
        )
    from construct_scene.pick_place import PickPlaceScene, RigidGraspObject

    if args.task == "grasp":
        from construct_scene.grasp import GraspScene

        return GraspScene(
            app, assets, grasp_object=RigidGraspObject(OBJECTS[args.object]), **scene_options
        )

    return PickPlaceScene(
        app,
        assets,
        grasp_object=RigidGraspObject(OBJECTS[args.object]),
        placement_target=make_target(args.target),
        **scene_options,
    )


@contextmanager
def simulation_session(args, template, *, use_client=True, metadata=None):
    """Own simulation lifetime and shared setup for task entry points."""
    client = (
        None
        if not use_client or args.observe_only
        else VisionClient(
            args.model,
            args.base_url,
            args.keys_file,
            max_tokens=args.max_tokens,
            chat_connection_mode=args.chat_connection_mode,
            chat_recent_turns=args.chat_recent_turns,
            image_encoding=args.image_encoding,
            reasoning_effort=args.reasoning_effort,
            system_prompt=template.system,
            label_images=args.label_images,
            provider=args.provider,
            local_socket=args.local_socket,
        )
    )
    if args.output is None:
        if client is not None:
            group = args.model
        elif (metadata or {}).get("mode") == "local_physics_diagnostic":
            group = "physics_diagnostics"
        elif getattr(args, "resume_from", None):
            group = "action_replays"
        else:
            group = "scene_observations"
        args.output = default_run_directory(group, output_task(args), model_run=client is not None)
        args.output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {args.output.resolve()}", flush=True)
    app = start_app(args)
    scene = None
    try:
        scene_options = {"config": args.scene_config}
        if args.position_config is not None:
            scene_options["position_randomization"] = args.position_config
        scene = create_task_scene(app, args.assets, args, **scene_options)
        scene.prepare(args.output)
        (args.output / "physics_config.json").write_text(
            json.dumps(args.scene_config.to_dict(), indent=2)
        )
        scene.prompt_template = template
        (args.output / "prompt_template.txt").write_text(template.observation)
        (args.output / "prompt_source.txt").write_text(template.source)
        if template.system is not None:
            (args.output / "system_prompt.txt").write_text(template.system)
        (args.output / "run_config.json").write_text(
            json.dumps(
                {
                    "system_prompt_file": str(args.system_prompt.resolve())
                    if args.system_prompt
                    else (
                        str(args.prompt_template.resolve()) if template.system else None
                    ),
                    "prompt_source_snapshot": str(
                        (args.output / "prompt_source.txt").resolve()
                    ),
                    "system_prompt_snapshot": str(
                        (args.output / "system_prompt.txt").resolve()
                    )
                    if template.system
                    else None,
                    "image_source_labels": args.label_images,
                    "prompt_file": str(args.prompt_template.resolve()),
                    "prompt_snapshot": str(
                        (args.output / "prompt_template.txt").resolve()
                    ),
                    "motion_format": "pipe",
                    "motion_frame": TCP_FRAME,
                    "config": args.config,
                    "physics_config": args.scene_config.to_dict(),
                    "position_randomization": args.position_config.to_dict()
                    if args.position_config
                    else {"enabled": False},
                    "evaluation_version": (
                        "pick_place_no_retreat_v1" if args.target == "blue_pad"
                        else "pick_place_plate_vertices75_no_margin_v4"
                    )
                    if args.task == "pick_place"
                    else f"{args.task}_v1",
                    "schema_version": 3,
                    "object": args.object if args.task in ("pick_place", "grasp") else None,
                    "goal_asset": args.target if args.task == "pick_place" else None,
                    "temperature": DEFAULT_TEMPERATURE if args.provider != "openai" else None,
                    "task": args.task,
                    **({"book_occlusion": args.book_occlusion} if args.book_occlusion else {}),
                    **({"book_side_grasp_hint": True} if args.book_side_grasp_hint else {}),
                    "api_provider": args.provider,
                    "model": args.model,
                    "base_url": args.base_url,
                    "instruction": args.instruction,
                    "gpu": args.gpu,
                    "runtime": scene.runtime,
                    "assets": str(scene.assets),
                    "mode": "observation" if args.observe_only else "closed_loop",
                    "chat_connection_mode": args.chat_connection_mode,
                    "chat_recent_turns": args.chat_recent_turns,
                    "image_encoding": args.image_encoding,
                    "jpeg_quality": 90 if args.image_encoding == "jpeg" else None,
                    "image_resize": False,
                    "reasoning_effort": None if args.provider == "local" else args.reasoning_effort,
                    "max_tokens": args.max_tokens,
                    "physics_dt": 1 / 120,
                    "tcp_offset_m": TCP_OFFSET,
                    "max_task_steps": args.max_task_steps,
                    **(metadata or {}),
                },
                indent=2,
            )
        )
        yield scene, client
    except BaseException:
        import traceback

        traceback.print_exc()
        app.app.post_quit(1)
        raise
    finally:
        try:
            if scene is not None and getattr(scene, "recording", False):
                scene.finish()
        finally:
            app.close()


def run_loop(args, scene, client, *, start_index=1):
    for index in range(start_index, args.max_task_steps + 1):
        if (args.output / "STOP").exists():
            print(
                f"Trial stopped by {args.output / 'STOP'}; saving current physical state.",
                flush=True,
            )
            capture(scene, args.output / "final")
            break
        folder = args.output / f"step_{index:03d}"
        info, images = capture(scene, folder)
        instruction = scene.instruction_for_step(args.instruction, index)
        prompt = prompt_for(scene, info, instruction)
        (folder / "prompt.txt").write_text(prompt)
        if args.observe_only:
            break
        print(f"VLM STEP {index}: querying {args.model}", flush=True)
        response = client.chat(
            prompt, images, context_path=folder / "context.json", step_index=index
        )
        (folder / "response.txt").write_text(response)
        (args.output / "api_usage.json").write_text(json.dumps(client.usage, indent=2))
        print(response, flush=True)
        try:
            motion = parse_vlm_motion(response)
            validate_motion_limits(
                motion, scene.config.max_translation_cm, scene.config.max_rotation_deg
            )
            (folder / "action.json").write_text(
                json.dumps(motion_to_dict(motion), indent=2)
            )
            if motion.task_state == 1:
                scene.step_seconds(scene.config.completion_settle_s)
            else:
                target = execute(scene, motion)
                (folder / "target_hand_world.json").write_text(
                    json.dumps(target.tolist())
                )
        except (ValueError, RuntimeError) as error:
            print("EXECUTION FEEDBACK:", str(error), flush=True)
            (folder / "execution_error.txt").write_text(str(error))
        evaluation = scene.evaluate()
        (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
        if evaluation["success"]:
            print("PHYSICAL TASK SUCCESS:", args.task, flush=True)
            capture(scene, args.output / "final")
            break


def finish_run(args, scene):
    # Isaac Sim fast shutdown can terminate the process in app.close().
    # Save and validate the result while simulation_session still handles errors.
    if getattr(scene, "recording", False):
        scene.finish()
    result = scene.result
    if not args.observe_only and not result["success"]:
        completed_turns = len(list(args.output.glob("step_*/response.txt")))
        raise RuntimeError(
            f"Task did not succeed; {completed_turns} replies recorded (limit {args.max_task_steps}); inspect {args.output}"
        )
    print("RESULT", json.dumps(result), flush=True)


def main():
    parser = build_parser()
    args = parser.parse_args()
    templates = configure_args(parser, args)
    with simulation_session(args, templates) as (scene, client):
        run_loop(args, scene, client)
        finish_run(args, scene)


if __name__ == "__main__":
    main()
