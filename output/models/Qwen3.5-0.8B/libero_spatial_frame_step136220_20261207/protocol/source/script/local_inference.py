"""Run a Transformers vision model with local weights and Unix socket transport."""

import argparse
import base64
import io
import json
from multiprocessing.connection import Listener
from pathlib import Path
import traceback


def transformers_messages(messages):
    from PIL import Image

    converted = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    encoded = part["image_url"]["url"].split(",", 1)[1]
                    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                        rgb = image.convert("RGB")
                    parts.append({"type": "image", "image": rgb})
                else:
                    parts.append(part)
            content = parts
        converted.append({"role": message["role"], "content": content})
    return converted


def decode_reply(tokenizer, token_ids, end_think_id=None):
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    if end_think_id is None:
        return {"content": decode(token_ids)}
    if end_think_id not in token_ids:
        return {"content": "", "reasoning_content": decode(token_ids).strip(), "reasoning_complete": False}
    end = token_ids.index(end_think_id)
    return {
        "content": decode(token_ids[end + 1:]).strip(),
        "reasoning_content": decode(token_ids[:end]).strip(),
        "reasoning_complete": True,
    }


def generate(model, processor, request, *, end_think_id=None, qwen35_sampling=False):
    import torch

    messages = transformers_messages(request["messages"])
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    inputs.pop("token_type_ids", None)
    prompt_tokens = inputs.input_ids.shape[-1]
    options = {"do_sample": False}
    usage = {"prompt_tokens": prompt_tokens}
    if qwen35_sampling:
        # Qwen3.5's general-purpose thinking preset penalizes tokens already generated,
        # including reasoning tokens, once per distinct token. Exclude the input prompt.
        def presence_penalty(input_ids, scores):
            seen = input_ids[:, prompt_tokens:]
            return scores.scatter(1, seen, scores.gather(1, seen) - 1.5)

        seed = 42 + (request.get("step_index") or 1) - 1
        torch.manual_seed(seed)
        options = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20,
                       min_p=0.0, repetition_penalty=1.0)
        usage["decoding"] = {**options, "presence_penalty": 1.5, "thinking": True, "seed": seed}
        options["logits_processor"] = [presence_penalty]
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=request["max_tokens"], **options,
        )[0, prompt_tokens:]
    reply = decode_reply(processor.tokenizer, generated.tolist(), end_think_id)
    return {
        **reply,
        "finish_reason": "length" if generated.numel() == request["max_tokens"] else "stop",
        "backend": "transformers_bf16",
        "usage": {**usage, "completion_tokens": generated.numel()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--max-gpu-memory-gib", type=int, nargs="+")
    parser.add_argument("--thinking", action="store_true", help="Read Qwen Thinking actions after </think>")
    parser.add_argument("--qwen35-thinking-sampling", action="store_true",
                        help="Use Qwen3.5's native thinking template and recommended general sampling preset")
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must point to a downloaded checkpoint directory")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    max_memory = None
    if args.max_gpu_memory_gib:
        if len(args.max_gpu_memory_gib) != torch.cuda.device_count():
            parser.error("--max-gpu-memory-gib requires one value per visible GPU")
        max_memory = {
            gpu: f"{limit}GiB" for gpu, limit in enumerate(args.max_gpu_memory_gib)
        }
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    end_think_id = None
    if args.thinking or args.qwen35_thinking_sampling:
        marker_ids = processor.tokenizer.encode("</think>", add_special_tokens=False)
        if len(marker_ids) != 1:
            parser.error("The Thinking tokenizer must encode </think> as a single token")
        end_think_id = marker_ids[0]
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, local_files_only=True,
        device_map="sequential", max_memory=max_memory, attn_implementation="sdpa",
    ).eval()
    with Listener(str(args.socket), family="AF_UNIX", backlog=8) as listener:
        placement = getattr(model, "hf_device_map", None) or model.device
        print(f"LOCAL INFERENCE READY {args.socket} {placement}", flush=True)
        while True:
            with listener.accept() as connection:
                try:
                    request = json.loads(connection.recv_bytes(128 * 1024 * 1024))
                    result = generate(model, processor, request, end_think_id=end_think_id,
                                      qwen35_sampling=args.qwen35_thinking_sampling)
                except Exception as error:
                    traceback.print_exc()
                    result = {"error": f"{type(error).__name__}: {error}"}
                try:
                    connection.send_bytes(json.dumps(result).encode())
                except OSError:
                    continue


if __name__ == "__main__":
    main()
