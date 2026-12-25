#!/usr/bin/env python3
"""Build single-step wrist-optical OSC labels from a complete Frame SFT dataset."""

import argparse
import errno
import hashlib
import json
import os
import shutil
import tempfile
from itertools import groupby
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from convert_libero_hdf5 import format_answer, render_prompt, task_slug, utc_now


PROJECT = Path(__file__).resolve().parents[1]
SCHEMA = "wrist_optical_osc_h1"
OPTICAL_TO_OPENGL = Rotation.from_matrix(np.diag([1., -1., -1.]))


def optical_to_hand(model_xml):
    root = ElementTree.fromstring(model_xml)
    camera = root.find(".//body[@name='robot0_right_hand']/camera[@name='robot0_eye_in_hand']")
    if camera is None or "quat" not in camera.attrib or camera.get("mode", "fixed") != "fixed":
        raise ValueError("Expected a fixed eye-in-hand camera with a hand-relative quaternion")
    w, x, y, z = map(float, camera.attrib["quat"].split())
    return Rotation.from_quat([x, y, z, w]) * OPTICAL_TO_OPENGL


def materialize_image(source, target):
    # A complete output can be moved independently of the Frame dataset.
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, target)


def encode_row(row, target_index, camera_to_world, control_hz, template):
    meta = row["metadata"]
    action = meta["action"].copy()
    for field in ("translation_cm", "rotation_axis_angle_deg"):
        action[field] = camera_to_world.apply(action[field], inverse=True).tolist()
    meta.update(action=action, action_schema=SCHEMA, action_coordinate_frame="current_wrist_optical",
                target_frame_index=target_index, control_hz=control_hz)
    row["id"] += f"_to_{target_index:06d}_wrist1"
    row["prompt"] = render_prompt(template, meta["instruction"], meta["current_gripper_openness"],
                                  meta["current_ee_position_m"], meta["current_ee_axis_angle_rad"])
    row["answer"] = format_answer(meta["task_state"], action)
    row["messages"][0]["content"][-1]["text"] = row["prompt"]
    row["messages"][1]["content"][0]["text"] = row["answer"]
    return row


def convert_episode(rows, demo, slug, name, source, stage, template, hz, output, digest):
    length = len(demo["actions"])
    orientations = demo["obs/ee_ori"][:]
    camera_to_world = Rotation.from_rotvec(orientations) * optical_to_hand(demo.attrs["model_file"])
    image_dir = Path("images") / slug / name
    (stage / image_dir).mkdir(parents=True)
    count = 0
    for t, row in enumerate(rows):
        meta = row["metadata"]
        target = min(t + 1, length - 1)
        terminal = t == length - 1
        if (meta["action_coordinate_frame"] != "robosuite_base_frame"
                or meta["observation_frame_index"] != t or meta["supervised_action_index"] != target
                or meta["terminal_observation"] != terminal
                or meta["alignment"] != ("terminal_no_op" if terminal else "next")
                or t >= length or not np.array_equal(meta["current_ee_axis_angle_rad"], orientations[t])):
            raise ValueError(f"Frame/HDF5 alignment or coordinate mismatch at {row['id']}")
        expected = [str(image_dir / f"frame_{t:06d}_{view}.png") for view in ("agentview", "eye_in_hand")]
        user_content = row["messages"][0]["content"]
        if (row["images"] != expected or [part.get("image") for part in user_content[:-1]] != expected
                or user_content[-1]["text"] != row["prompt"]
                or row["messages"][1]["content"][0]["text"] != row["answer"]):
            raise ValueError(f"Unexpected two-view Frame conversation at {row['id']}")
        for relative in expected:
            materialize_image(source / relative, stage / relative)
        new_row = encode_row(row, target, camera_to_world[t], hz, template)
        encoded = (json.dumps(new_row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        output.write(encoded)
        digest.update(encoded)
        count += 1
    if count != length:
        raise ValueError(f"{slug}/{name}: {count} Frame rows for {length} HDF5 observations")
    return count


def read_rows(stream, digest):
    for line in stream:
        digest.update(line)
        yield json.loads(line)


def build(source, hdf5_dir, stage):
    frame = json.loads((source / "dataset.json").read_text())
    expected = {"alignment": "next", "frame_stride": 1, "action_step_count": 1,
                "action_coordinate_frame": "robosuite_base_frame", "include_terminal_no_op": True,
                "image_order": ["agentview", "eye_in_hand"], "image_format": "png"}
    if any(frame[key] != value for key, value in expected.items()):
        raise ValueError("Expected a complete, single-step, two-PNG-view Frame dataset with next alignment")
    template_path = PROJECT / "prompt_jev_wrist1.txt"
    template = template_path.read_text()
    (stage / template_path.name).write_text(template)
    frame_hash, output_hash = hashlib.sha256(), hashlib.sha256()
    tasks = {task["task_slug"]: task for task in frame["tasks"]}
    counts, episodes = {}, 0
    with (source / "samples.jsonl").open("rb") as src, (stage / "samples.jsonl").open("wb") as out:
        rows = read_rows(src, frame_hash)
        for slug, task_rows in groupby(rows, key=lambda row: row["metadata"]["task_slug"]):
            task = tasks[slug]
            path = hdf5_dir / Path(task["source_hdf5"]).name
            if slug in counts or task_slug(path) != slug:
                raise ValueError(f"Unexpected task source or ordering for {slug}")
            with h5py.File(path) as h5:
                data = h5["data"]
                hz = json.loads(data.attrs["env_args"])["env_kwargs"]["control_freq"]
                demos = set()
                counts[slug] = 0
                for name, demo_rows in groupby(task_rows, key=lambda row: row["metadata"]["demo"]):
                    counts[slug] += convert_episode(demo_rows, data[name], slug, name, source, stage,
                                                    template, hz, out, output_hash)
                    demos.add(name)
                if demos != set(data) or len(demos) != task["demo_count"] or counts[slug] != task["sample_count"]:
                    raise ValueError(f"Incomplete Frame coverage for {slug}")
                episodes += len(demos)
            print(f"{slug}: {counts[slug]} samples", flush=True)
    if counts.keys() != tasks.keys() or sum(counts.values()) != frame["sample_count"]:
        raise ValueError("Frame task or sample count mismatch")
    spec = dict(frame, created_at_utc=utc_now(), source="Frame single-step SFT with LIBERO MJCF wrist extrinsics",
                action_schema=SCHEMA, action_coordinate_frame="current_wrist_optical",
                prompt_template=template_path.name, frame_samples_sha256=frame_hash.hexdigest(),
                samples_sha256=output_hash.hexdigest(), demo_count=episodes, terminal_no_op_count=episodes,
                frame_dataset=str(source), hdf5_directory=str(hdf5_dir))
    spec["conversion"] = dict(frame["conversion"], coordinate_change=(
        "R_world_optical = R_world_hand(obs/ee_ori[t]) @ R_hand_camera(MJCF) @ diag(1,-1,-1). "
        "Apply its transpose to both full-precision Frame vectors before text quantization."))
    (stage / "dataset.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-dir", type=Path, required=True, help="Frame dataset.json, samples.jsonl and images/")
    parser.add_argument("--hdf5-dir", type=Path, required=True, help="Directory of original LIBERO demo HDF5s")
    parser.add_argument("--output-dir", type=Path, required=True, help="New dataset directory")
    args = parser.parse_args()
    target = args.output_dir.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        build(args.frame_dir.resolve(), args.hdf5_dir.resolve(), stage)
        stage.rename(target)
    print(target)


if __name__ == "__main__":
    main()
