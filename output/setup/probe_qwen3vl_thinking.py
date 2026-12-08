"""Evaluate Thinking on fixed EASG frames before starting online physics."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "script"))
from client import VisionClient
from construct_scene.occluded_banana import BOOK_SIDE_GRASP_HINT
from motion import validate_motion_limits
from parse_util import parse_vlm_motion
from process_prompt import load_prompt
from settings import load_config

MODEL = "Qwen/Qwen3-VL-8B-Thinking"
FILES = ("external.png", "wrist_tcp.png", "wrist.png")
BASE = ROOT / "output" / "models"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("socket", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--template", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--probe", choices=("banana_initial", "banana_near_grasp", "book_after_switch", "book_after_switch_side_hint"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    template = load_prompt(a.template, load_config()) if a.template else None
    first = BASE / "Qwen@Qwen3-VL-8B-Instruct/occluded_banana_place/baseline/step_001"
    near = BASE / "gpt-6.2-sol/occluded_banana_place/baseline/step_013"
    book = BASE / "gpt-6.2-sol/occluded_banana_switch_book/baseline/step_012"
    probes = [
        ("banana_initial", first, ""),
        ("banana_near_grasp", near, ""),
        ("book_after_switch", book, ""),
        ("book_after_switch_side_hint", book, BOOK_SIDE_GRASP_HINT),
    ]
    for label, source, hint in probes:
        if a.probe is not None and a.probe != label:
            continue
        out = a.output / label
        out.mkdir()
        prompt = (source / "prompt.txt").read_text()
        start, body = prompt.split("Task:\n", 1)
        task, tail = body.split("\n\n", 1)
        if template:
            info = json.loads((source / "observation.json").read_text())
            prompt = template.render(info, task + hint)
        elif hint:
            prompt = f"{start}Task:\n{task}{hint}\n\n{tail}"
        (out / "prompt.txt").write_text(prompt)
        client = VisionClient(a.model, None, provider="local", local_socket=a.socket,
            label_images=True, chat_connection_mode="first-recent", chat_recent_turns=1,
            max_tokens=a.max_tokens)
        record = {"probe": label, "source": str(source), "side_grasp_hint": bool(hint)}
        start_at = time.monotonic()
        try:
            reply = client.chat(prompt, [source / name for name in FILES], context_path=out / "context.json",
                step_index=int(source.name.split("_")[-1]))
            (out / "response.txt").write_text(reply)
            record["response"] = reply
            motion = parse_vlm_motion(reply)
            validate_motion_limits(motion, 6.0, 60.0)
            record.update(valid_action=True, task_state=motion.task_state,
                distance_cm=motion.translation.distance_cm, angle_deg=motion.rotation.angle_deg,
                gripper=motion.gripper.state, usage=client.usage[-1]["usage"])
        except (RuntimeError, ValueError) as error:
            record.update(valid_action=False, error=str(error))
            if client.usage:
                record["usage"] = client.usage[-1]["usage"]
        record["seconds"] = time.monotonic() - start_at
        (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
