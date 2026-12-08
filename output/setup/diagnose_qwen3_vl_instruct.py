"""Controlled inference probes on saved EASG images with the original BF16 checkpoint."""
import base64
import io
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "script"))
from local_inference import transformers_messages

CHECKPOINT = Path("/data/bennett/loc/models/Qwen3-VL-8B-Instruct")
TASK_DIR = ROOT / "output/models/Qwen@Qwen3-VL-8B-Instruct/occluded_banana_place"
ORIGINAL = TASK_DIR / "baseline"
GPT = ROOT / "output/models/gpt-6.2-sol/occluded_banana_place/baseline"
FILES = ("external.png", "wrist_tcp.png", "wrist.png")
NO_MOTION = "\nNo-motion example:\n0|+0.00,+0.00,+0.00,+0.00|+0.00,+0.00,+1.00,+0.00|+0.00\n"
OUTPUT = TASK_DIR / "inference_probes/qwen3_vl_8b_instruct_diagnosis.jsonl"


def observation(folder, prompt, scene_images=True, labels=True, remove_overlay=False):
    if labels:
        heading = (
            "[CURRENT task conversation: step 1. Keep the FIRST conversation "
            "plus the latest 1 completed conversation(s), with images and replies, "
            "without duplicates. Retained previous steps: []. Omitted previous steps: []. "
            "Images in THIS message are current. Historical model answers are proposed actions, "
            "not proof of successful execution. Follow the requested action output format.]"
        )
        parts = [{"type": "text", "text": heading}, {"type": "text", "text": prompt}]
    else:
        parts = [{"type": "text", "text": prompt}]
    for name in FILES:
        if labels:
            parts.append({"type": "text", "text": f"Image source: observation {folder.name}, camera file {name}. Match this ID to the CURRENT OBSERVATION heading."})
        source = "wrist.png" if remove_overlay and name == "wrist_tcp.png" else name
        with Image.open(folder / source) as src:
            image = src.convert("RGB") if scene_images else Image.new("RGB", src.size)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
    return transformers_messages([{"role": "user", "content": parts}])


def main():
    processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        CHECKPOINT, dtype=torch.bfloat16, local_files_only=True, device_map="sequential",
        max_memory={0: "9GiB", 1: "10GiB"}, attn_implementation="sdpa",
    ).eval()
    initial = ORIGINAL / "step_001"
    close = GPT / "step_013"
    init_prompt = (initial / "prompt.txt").read_text()
    later_prompt = (close / "prompt.txt").read_text()
    question = "Name the visible objects on the workmat and describe how they are positioned relative to each other. Use one short sentence."
    directive = "\nIf the task is incomplete and the target is not yet aligned with the gripper, use a nonzero translation toward it instead of staying in place.\n"
    assert NO_MOTION in init_prompt and NO_MOTION in later_prompt
    probes = [
        ("baseline", initial, init_prompt, True, True, None),
        ("baseline_later_frame", close, later_prompt, True, True, None),
        ("black_pixels_same_prompt", initial, init_prompt, False, True, None),
        ("omit_no_motion_example", initial, init_prompt.replace(NO_MOTION, "\n"), True, True, None),
        ("omit_no_motion_example_later", close, later_prompt.replace(NO_MOTION, "\n"), True, True, None),
        ("omit_history_and_source_labels", initial, init_prompt, True, False, None),
        ("ask_for_progress", initial, init_prompt + directive, True, True, None),
        ("caption_real_pixels", initial, question, True, False, None),
        ("caption_black_pixels", initial, question, False, False, None),
    ]
    probes += [("checkpoint_sampling", initial, init_prompt, True, True, seed) for seed in range(8)]
    output = OUTPUT
    if "--controls" in sys.argv:
        output = OUTPUT.with_name(OUTPUT.stem + "_controls.jsonl")
        think_in_words = (
            "Use the current images. The task is to grasp the banana. Describe the next small "
            "gripper motion that helps reach it, in one sentence. Do not emit a numeric action."
        )
        compact = (
            "Control the open gripper to approach the exposed banana. The middle image shows "
            "the TCP origin and its axes. +Z moves toward the board. If the target is distant, "
            "choose a nonzero small translation toward it, leaving the gripper open, and observe again. "
            "Use 1 to 6 cm for a translation. Return exactly task_state|dx,dy,dz,distance_cm|ax,ay,az,angle_deg|gripper_state "
            "with explicit signs and two decimals for every number except task_state. "
            "Valid movement example: 0|+0.00,+0.00,+1.00,+3.00|+0.00,+0.00,+1.00,+0.00|+1.00"
        )
        insist = (
            "For a format-only diagnostic, output exactly one action that translates 3 cm along +Z, "
            "with no rotation and the gripper open; the task is incomplete. Format: "
            "task_state|dx,dy,dz,distance_cm|ax,ay,az,angle_deg|gripper_state. "
            "Write an explicit sign and two decimals for all nine values after task_state."
        )
        assert "+27.84 cm" in init_prompt
        probes = [
            ("describe_next_move", initial, think_in_words, True, False, None),
            ("format_only_fixed_motion", initial, insist, True, False, None),
            ("compact_action_prompt", initial, compact, True, False, None),
            ("counterfactual_depth_greedy", initial, init_prompt.replace("+27.84 cm", "+13.42 cm"), True, True, None),
        ]
        probes += [("counterfactual_depth_sampling", initial, init_prompt.replace("+27.84 cm", "+13.42 cm"), True, True, seed) for seed in (4,5,6)]
    if "--visual-controls" in sys.argv:
        output = OUTPUT.with_name(OUTPUT.stem + "_visual_controls.jsonl")
        counterfeit = init_prompt.replace("+27.84 cm", "+13.42 cm")
        string_only = (
            "This is a controller formatting check. Output the exact action below as a single line. "
            "0|+0.00,+0.00,+1.00,+3.00|+0.00,+0.00,+1.00,+0.00|+1.00"
        )
        options = (
            "The arm is above a board. Start to approach the exposed banana with the gripper open. "
            "Pick the single motion below that best advances toward the banana in the current image. "
            "Copy the chosen action exactly, without a letter or explanation.\n"
            "A. Move 3 cm along TCP +Z toward the board. "
            "0|+0.00,+0.00,+1.00,+3.00|+0.00,+0.00,+1.00,+0.00|+1.00\n"
            "B. Move 3 cm along TCP -Z away from the board. "
            "0|+0.00,+0.00,-1.00,+3.00|+0.00,+0.00,+1.00,+0.00|+1.00\n"
            "C. Stay still. 0|+0.00,+0.00,+0.00,+0.00|+0.00,+0.00,+1.00,+0.00|+1.00"
        )
        probes = [
            ("raw_without_overlay_greedy", initial, init_prompt, True, True, None),
            ("raw_without_overlay_counterfactual_greedy", initial, counterfeit, True, True, None),
            ("raw_without_overlay_counterfactual_sampling", initial, counterfeit, True, True, 4),
            ("raw_without_overlay_counterfactual_sampling", initial, counterfeit, True, True, 5),
            ("directive_with_literal_line", initial, string_only, True, False, None),
            ("choose_bounded_action", initial, options, True, False, None),
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as log:
        for name, folder, prompt, real_images, labels, seed in probes:
            msgs = observation(folder, prompt, real_images, labels, remove_overlay=name.startswith("raw_without_overlay"))
            inputs = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
            inputs.pop("token_type_ids", None)
            if seed is not None:
                torch.manual_seed(seed)
            prompt_tokens = inputs.input_ids.shape[-1]
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=160, do_sample=seed is not None)[0, prompt_tokens:]
            answer = processor.decode(out.tolist(), skip_special_tokens=True)
            action = re.fullmatch(r"([01])\|([^|]+)\|([^|]+)\|([+-]\d+\.\d{2})", answer.strip())
            distance, angle = (float(action[2].split(",")[-1]), float(action[3].split(",")[-1])) if action else (None, None)
            record = dict(probe=name, observation=str(folder.relative_to(ROOT)), seed=seed,
                real_images=real_images, labels=labels, prompt_tokens=prompt_tokens,
                image_grid=inputs.image_grid_thw.tolist(), response=answer, translation_cm=distance, rotation_deg=angle)
            line = json.dumps(record, ensure_ascii=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)


if __name__ == "__main__":
    main()
