"""Forward the EASG Unix protocol to one local vLLM server and time streamed tokens."""
import argparse
import json
from multiprocessing.connection import Listener
from pathlib import Path
import time

import httpx

MODEL = "ykarout/Qwen3.5-9B-NVFP4"
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                presence_penalty=1.5, repetition_penalty=1.0)

def stream_once(client, request, min_tokens=0, runtime="vllm"):
    seed = 41 + request["step_index"]
    payload = dict(model=request.get("model", MODEL), messages=request["messages"], max_tokens=request["max_tokens"],
                   stream=True, stream_options={"include_usage": True}, return_token_ids=True,
                   stop_token_ids=[248044, 248046],
                   chat_template_kwargs={"enable_thinking": True}, seed=seed, **SAMPLING)
    if runtime == "sglang":
        payload.pop("return_token_ids")
    if min_tokens:
        payload.update(min_tokens=min_tokens, ignore_eos=True)
    start = time.perf_counter()
    first = last = None
    first_count = seen = 0
    parts = []
    usage = None
    finish = None
    has_reasoning = False
    with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        if response.is_error:
            raise ValueError(f"HTTP {response.status_code} {response.read()[:600]!r}")
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(str(data["error"])[:600])
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                delta = choice["delta"]
                ids = choice.get("token_ids") or []
                thought = delta.get("reasoning") or delta.get("reasoning_content")
                has_reasoning |= bool(thought)
                text = delta.get("content")
                if text: parts.append(text)
                if ids or text or thought:
                    now = time.perf_counter()
                    seen += len(ids)
                    if first is None: first, first_count = now, len(ids)
                    last = now
                finish = choice.get("finish_reason") or finish
    elapsed = time.perf_counter() - start
    if not usage or first is None or not finish:
        raise RuntimeError("Incomplete local inference stream")
    total = usage["completion_tokens"]
    interval = last - first
    timed_tokens = (seen - first_count) if seen else (total - 1)
    metrics = dict(ttft_s=first-start, decode_s=interval, request_s=elapsed,
                   decode_tokens=timed_tokens, streamed_token_ids=seen,
                   decode_tokens_per_s=timed_tokens/interval if interval else None)
    content = "".join(parts).strip()
    usage.update(timing=metrics, decoding={**SAMPLING,"thinking": True,"seed": seed})
    return dict(content=content, reasoning_complete=bool(content), saw_reasoning=has_reasoning,
                finish_reason=finish, backend=runtime+"_modelopt_nvfp4", usage=usage)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    endpoint = parser.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--uds", type=Path)
    endpoint.add_argument("--port", type=int)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--runtime", choices=("vllm", "sglang"), default="vllm")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--listen", type=Path)
    group.add_argument("--benchmark", type=Path, help="Initial EASG step directory")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()
    transport = httpx.HTTPTransport(uds=str(args.uds)) if args.uds else httpx.HTTPTransport()
    base_url = "http://localhost" if args.uds else f"http://127.0.0.1:{args.port}"
    client = httpx.Client(transport=transport,base_url=base_url,timeout=httpx.Timeout(None,connect=15))
    with client, args.report.open("a", buffering=1) as log:
        if args.benchmark:
            import sys
            sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"script"))
            from client import VisionClient
            cfg = json.loads((args.benchmark/"context.json").read_text())
            vc = VisionClient(args.model,None,max_tokens=args.tokens,provider="local",local_socket="unused",
                              chat_connection_mode="first-recent",chat_recent_turns=1,label_images=True)
            paths = [args.benchmark / Path(p).name for p in cfg["current"]["images"]]
            _,msgs,_ = vc._prepare_context((args.benchmark/"prompt.txt").read_text(),paths,None,1,"local")
            for phase in ["warmup", "measured_1", "measured_2"]:
                n = 32 if phase=="warmup" else args.tokens
                reply=stream_once(client,dict(model=args.model,messages=msgs,max_tokens=n,step_index=1),min_tokens=n,runtime=args.runtime)
                assert reply["usage"]["completion_tokens"]==n
                print(json.dumps(dict(phase=phase,usage=reply["usage"])),file=log)
            return
        with Listener(str(args.listen), family="AF_UNIX",backlog=8) as listener:
            while True:
                with listener.accept() as connection:
                    try:
                        request=json.loads(connection.recv_bytes(128*1024*1024))
                        reply=stream_once(client,request,runtime=args.runtime)
                        print(json.dumps(dict(step=request["step_index"],model=request["model"],
                                        finish=reply["finish_reason"],had_final=bool(reply["content"]),
                                        usage=reply["usage"])),file=log)
                    except Exception as error:
                        reply={"error":f"{type(error).__name__}: {error}"}
                        print(json.dumps(reply),file=log)
                    try: connection.send_bytes(json.dumps(reply).encode())
                    except OSError: continue

if __name__ == "__main__":
    main()
