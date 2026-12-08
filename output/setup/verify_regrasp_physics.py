"""Replay the slipped grasp and test recovery with simulator geometry in Isaac Sim."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "script"))
from observation import capture
from parse_util import GripperCommand, MotionCommand, RotationCommand, TranslationCommand, motion_as_pipe, motion_to_dict
from replay import replay_actions, replay_parser, validate_source
from run import configure_args, execute, simulation_session


def recover(scene, first_index):
    index = first_index - 1

    def act(phase, opening, delta=(0, 0, 0), rotation=(0, 0, 0)):
        nonlocal index
        index += 1
        pose = scene.tcp_matrix()
        delta = pose[:3, :3].T @ np.asarray(delta, dtype=float)
        distance = float(np.linalg.norm(delta))
        rot = np.asarray(rotation, dtype=float)
        angle = float(np.linalg.norm(rot))
        action = MotionCommand(
            0,
            TranslationCommand(delta / distance if distance else delta, 100 * distance),
            RotationCommand(rot / angle if angle else np.array([0., 0., 1.]), np.degrees(angle)),
            GripperCommand(state=opening),
        )
        folder = scene.output / f"step_{index:03d}"
        capture(scene, folder)
        (folder / "diagnostic_command.txt").write_text(f"{phase}\n{motion_as_pipe(action)}\n")
        (folder / "action.json").write_text(json.dumps(motion_to_dict(action), indent=2))
        print(f"DIAGNOSTIC STEP {index}: {phase} {motion_as_pipe(action)}", flush=True)
        try:
            execute(scene, action)
        finally:
            result = scene.evaluate()
            (folder / "evaluation.json").write_text(json.dumps(result, indent=2))
        print("STATE", json.dumps({
            "banana": result["final_block_position"],
            "gripper_m": float(sum(scene.robot.get_joint_positions()[scene.finger_indices])),
            "contact_n": scene.contacts(),
            "max_lift_m": result["max_lift_m"],
            "success": result["success"],
        }), flush=True)

    def move(phase, target, opening, tolerance=0.006):
        for _ in range(10):
            delta = np.asarray(target) - scene.tcp_matrix()[:3, 3]
            distance = np.linalg.norm(delta)
            if distance < tolerance:
                return
            act(phase, opening, delta * min(1.0, 0.055 / distance))
        raise RuntimeError(f"Position did not converge during {phase}")

    def center_and_yaw(bias):
        points = scene.grasp_object.points()
        xy = points[:, :2]
        _, vectors = np.linalg.eigh(np.cov(xy.T))
        long_axis = vectors[:, -1]
        coordinate = xy @ long_axis
        mid = (np.min(coordinate) + np.max(coordinate)) / 2 + bias
        body = points[np.abs(coordinate - mid) < 0.009]
        center = np.median(body[:, :2], axis=0)
        height = max(scene.config.workmat_top_m + 0.020, float(np.quantile(body[:, 2], 0.60)))
        jaw_axis = np.array([-long_axis[1], long_axis[0], 0.0])
        if np.dot(jaw_axis, scene.tcp_matrix()[:3, 0]) < 0:
            jaw_axis = -jaw_axis
        vertical = np.array([0.0, 0.0, -1.0])
        orientation = np.column_stack((jaw_axis, np.cross(vertical, jaw_axis), vertical))
        return center, height, orientation

    goal = scene.placement_target
    for attempt, bias in enumerate((0.0, 0.014, -0.014), 1):
        print(f"REGRASP ATTEMPT {attempt}", flush=True)
        act("reopen gripper", 1.0)
        current = scene.tcp_matrix()[:3, 3]
        overhead = max(0.90, current[2])
        move("raise open jaws", [*current[:2], overhead], 1.0)
        center, height, orientation = center_and_yaw(bias)
        for _ in range(3):
            rot = Rotation.from_matrix(scene.tcp_matrix()[:3, :3].T @ orientation).as_rotvec()
            angle = np.linalg.norm(rot)
            if angle < np.radians(2):
                break
            act("align jaws across the body", 1.0, rotation=rot * min(1.0, np.radians(54) / angle))
        move("align above the dropped banana", [*center, overhead], 1.0)
        move("approach the banana body", [*center, height], 1.0)
        act("close around the body", 0.0)
        move("test a 10 cm lift", [*center, height + 0.10], 0.0)
        held_center, _ = scene.grasp_object.pose()
        if held_center[2] - scene.initial_object[2] < 0.075:
            continue

        tcp = scene.tcp_matrix()[:3, 3]
        above_plate = [*(tcp[:2] + goal.center_xy - held_center[:2]), tcp[2]]
        move("carry the banana over the plate", above_plate, 0.0, tolerance=0.012)
        held_center, _ = scene.grasp_object.pose()
        if held_center[2] - scene.initial_object[2] < 0.055:
            continue

        bottom = np.min(scene.grasp_object.points()[:, 2])
        release_height = max(
            scene.config.workmat_top_m + 0.022,
            scene.tcp_matrix()[2, 3] - max(0.0, bottom - goal.support_height - 0.015),
        )
        move("lower the banana into the plate", [*above_plate[:2], release_height], 0.0, tolerance=0.012)
        act("release the banana", 1.0)
        tcp = scene.tcp_matrix()[:3, 3]
        move("retreat with open jaws", [*tcp[:2], tcp[2] + 0.10], 1.0, tolerance=0.012)
        scene.step_seconds(1.5)
        if scene.evaluate()["success"]:
            break

    capture(scene, scene.output / "final")
    return scene.finish()


def main():
    parser = replay_parser()
    args = parser.parse_args()
    template = configure_args(parser, args)
    frame = validate_source(parser, args)
    with simulation_session(
        args,
        template,
        use_client=False,
        metadata={"mode": "local_physics_diagnostic", "uses_simulator_geometry_for_recovery": True},
    ) as (scene, client):
        start = replay_actions(args, scene, client, frame)
        print("AFTER ORIGINAL SLIP", json.dumps(scene.evaluate()), flush=True)
        result = recover(scene, start)
        print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
