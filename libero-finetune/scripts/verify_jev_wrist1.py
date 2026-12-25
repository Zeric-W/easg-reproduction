#!/usr/bin/env python3
"""Check exported wrist labels against raw LIBERO commands and both recorded camera images."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from convert_libero_hdf5 import controller_config, converted_arm_action, sorted_demos
from evaluate import parse_action_text
from validate_dataset import validate_answer


def verify_episode(rows, dataset, task, name, demo, config):
    arm_actions = demo["actions"][:]
    rewards, dones = demo["rewards"][:], demo["dones"][:]
    obs = demo["obs"]
    frames = [obs[key][:] for key in ("agentview_rgb", "eye_in_hand_rgb")]
    orientation = Rotation.from_rotvec(obs["ee_ori"][:]).as_matrix()
    mount = ElementTree.fromstring(demo.attrs["model_file"]).find(
        ".//body[@name='robot0_right_hand']/camera[@name='robot0_eye_in_hand']")
    quat = np.fromstring(mount.attrib["quat"], sep=" ")
    gl_to_world = orientation @ Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    # MuJoCo camera's +X, -Y and -Z point right, down and forward in the image.
    optical_to_world = gl_to_world * np.array([1., -1., -1.])
    errors = np.zeros(2)
    for t, basis in enumerate(optical_to_world):
        row = next(rows)
        meta = row["metadata"]
        trace = row["id"]
        terminal = t == len(arm_actions) - 1
        idx = min(t + 1, len(arm_actions) - 1)
        state = int(max(rewards[idx], dones[idx])) if terminal else int(rewards[idx])
        if (meta["task_slug"], meta["demo"], meta["observation_frame_index"],
            meta["target_frame_index"], meta["supervised_action_index"],
            meta["task_state"], meta["terminal_observation"]) != (task, name, t, idx, idx, state, terminal):
            raise ValueError(f"{trace}: incorrect alignment or task state")
        if (len(row["images"]) != 2 or row["messages"][0]["content"] != [
            *({"type": "image", "image": path} for path in row["images"]), {"type": "text", "text": row["prompt"]}
        ] or row["messages"][1]["content"] != [{"type": "text", "text": row["answer"]}]):
            raise ValueError(f"{trace}: inconsistent multimodal conversation")
        for path, recorded in zip(row["images"], frames):
            pixels = recorded[t, ::-1] if meta["exported_vertical_flip"] else recorded[t]
            with Image.open(dataset / path) as actual:
                if not np.array_equal(np.asarray(actual), pixels):
                    raise ValueError(f"{trace}: incorrect image {path}")
        action = converted_arm_action(arm_actions[idx], config)
        world_move = np.zeros(3) if terminal else np.asarray(action["translation_cm"])
        world_turn = np.zeros(3) if terminal else np.asarray(action["rotation_axis_angle_deg"])
        # Conjugate the actual incremental rotation matrix as an independent
        # reference for transforming a rotation vector into another set of axes.
        wrist_move = basis.T @ world_move
        turn_matrix = Rotation.from_rotvec(world_turn, degrees=True).as_matrix()
        wrist_turn = Rotation.from_matrix(basis.T @ turn_matrix @ basis).as_rotvec(degrees=True)
        numeric = meta["action"]
        if not np.allclose([wrist_move, wrist_turn],
                           [numeric["translation_cm"], numeric["rotation_axis_angle_deg"]], atol=1e-10, rtol=0):
            raise ValueError(f"{trace}: full-precision wrist label disagrees with the HDF5 command")
        validate_answer(row["answer"], trace)
        parsed = parse_action_text(row["answer"])
        if (parsed.task_state != state or parsed.right_gripper != action["gripper_state"]
                or np.any([*parsed.left_translation_cm, *parsed.left_rotation_deg, parsed.left_gripper])):
            raise ValueError(f"{trace}: incorrect task, dummy arm or gripper")
        move_error_mm = 10 * np.linalg.norm(basis @ parsed.right_translation_cm - world_move)
        restored = basis @ Rotation.from_rotvec(parsed.right_rotation_deg, degrees=True).as_matrix() @ basis.T
        turn_error_deg = np.rad2deg(Rotation.from_matrix(restored.T @ turn_matrix).magnitude())
        # Each wrist component is rounded to 0.01 cm or degrees in the text.
        if move_error_mm > 0.087 or turn_error_deg > 0.0087:
            raise ValueError(f"{trace}: text action exceeds the rounding error budget")
        errors = np.maximum(errors, [move_error_mm, turn_error_deg])
    return len(arm_actions), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--hdf5-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads((args.dataset_dir / "dataset.json").read_text())
    count, episodes = 0, 0
    errors = np.zeros(2)
    with (args.dataset_dir / "samples.jsonl").open() as stream:
        rows = map(json.loads, stream)
        for task in spec["tasks"]:
            with h5py.File(args.hdf5_dir / Path(task["source_hdf5"]).name) as h5:
                data = h5["data"]
                config = controller_config(data)
                for name in sorted_demos(data):
                    n, e = verify_episode(rows, args.dataset_dir, task["task_slug"], name, data[name], config)
                    count += n
                    episodes += 1
                    errors = np.maximum(errors, e)
        if next(rows, None) is not None or count != spec["sample_count"] or episodes != spec["demo_count"]:
            raise ValueError("Coverage mismatch")
    print(json.dumps(dict(samples=count, demos=episodes, images_pixel_matched=2*count,
                          full_precision_action_matches=count, terminal_no_ops=episodes,
                          max_text_roundtrip_translation_mm=errors[0],
                          max_text_roundtrip_rotation_deg=errors[1]), indent=2))


if __name__ == "__main__":
    main()
