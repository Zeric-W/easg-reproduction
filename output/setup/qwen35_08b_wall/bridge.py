"""Connect one EASG Unix client to the shared, local BF16 vLLM engine."""
import argparse
import json
from multiprocessing.connection import Listener
from pathlib import Path
import sys
import time

import httpx

MODEL = "Qwen/Qwen3.5-0.8B"
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                presence_penalty=1.5, repetition_penalty=1.0)


def generate(client, request, thinking=False):
    began = time.monotonic()
    payload = dict(model=MODEL, messages=request["messages"], max_tokens=request["max_tokens"],
                   seed=41 + request["step_index"], chat_template_kwargs={"enable_thinking": thinking},
                   **SAMPLING)
    r = client.post("/v1/chat/completions", json=payload)
    if r.is_error:
        raise RuntimeError(f"{r.status_code} {r.text[:500]}")
    data = r.json()
    choice = data["choices"][0]
    usage = data["usage"]
    usage["request_s"] = time.monotonic() - began
    message = choice["message"]
    final = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    usage["finish_reason"] = choice["finish_reason"]
    usage["has_final_text"] = bool(final.strip())
    usage["reasoning_chars"] = len(reasoning)
    usage["enable_thinking"] = thinking
    return dict(content=final, finish_reason=choice["finish_reason"], reasoning_complete=bool(final.strip()),
                usage=usage, backend="vllm_bf16_thinking" if thinking else "vllm_bf16_non_thinking")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--listen", type=Path)
    group.add_argument("--warm", type=Path)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--stream-progress", type=Path, help="Trial directory for deadline-aware token telemetry")
    args = parser.parse_args()
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(args.engine)),
                      base_url="http://localhost", timeout=500) as client:
        if args.warm:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
            from client import VisionClient
            d = args.warm
            ctx = json.loads((d / "context.json").read_text())
            images = [d / Path(p).name for p in ctx["current"]["images"]]
            vc = VisionClient(MODEL, None, provider="local", local_socket="unused",
                              chat_connection_mode="first-recent", chat_recent_turns=1, label_images=True)
            _, messages, _ = vc._prepare_context((d / "prompt.txt").read_text(), images, None, 1, "local")
            reply = generate(client, dict(messages=messages, max_tokens=1024, step_index=1), args.thinking)
            assert reply["usage"]["prompt_tokens"] > 0
            assert reply["usage"]["reasoning_chars"] > 0 if args.thinking else reply["content"]
            print(json.dumps(reply, ensure_ascii=False))
            return
        with Listener(str(args.listen), family="AF_UNIX") as listener:
            while True:
                with listener.accept() as connection:
                    try:
                        request = json.loads(connection.recv_bytes(128*1024*1024))
                        if args.stream_progress:
                            from stream_progress import stream
                            result = stream(client, request, args.stream_progress)
                        else:
                            result = generate(client, request, args.thinking)
                    except Exception as error:
                        result = {"error": str(error)}
                    try:
                        connection.send_bytes(json.dumps(result).encode())
                    except OSError:
                        pass


if __name__ == "__main__":
    main()
