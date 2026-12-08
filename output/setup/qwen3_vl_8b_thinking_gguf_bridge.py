"""Forward EASG local messages to llama.cpp over a private UNIX socket."""
import argparse
import json
from multiprocessing.connection import Listener

import httpx

BACKEND = "llama_cpp_q4_k_m_mmproj_q8_0"


def generate(client, request, reasoning_budget):
    data = {
        "model": request["model"],
        "messages": request["messages"],
        "temperature": 0.0,
        "max_tokens": request["max_tokens"],
    }
    if reasoning_budget is not None:
        data["reasoning_budget_tokens"] = reasoning_budget
    response = client.post("/v1/chat/completions", json=data)
    response.raise_for_status()
    payload = response.json()
    choice = payload["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    thought = message.get("reasoning_content") or ""
    finish = choice.get("finish_reason")
    # Some llama.cpp builds return the closing marker in content instead of a
    # separate reasoning field.
    if "</think>" in content:
        before, content = content.split("</think>", 1)
        thought = thought or before.removeprefix("<think>")
    elif "<think>" in content:
        thought, content = content.removeprefix("<think>"), ""
    return {
        "content": content.strip(),
        "reasoning_content": thought.strip(),
        "reasoning_complete": bool(content.strip()),
        "finish_reason": finish,
        "backend": BACKEND,
        "usage": {**payload["usage"], "reasoning_budget": reasoning_budget},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llama-socket", required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--reasoning-budget", type=int)
    a = p.parse_args()
    transport = httpx.HTTPTransport(uds=a.llama_socket)
    with httpx.Client(transport=transport, base_url="http://localhost", timeout=600) as client:
        client.get("/health").raise_for_status()
        with Listener(a.socket, family="AF_UNIX", backlog=8) as server:
            print("LOCAL INFERENCE READY", BACKEND, a.socket, flush=True)
            while True:
                with server.accept() as connection:
                    try:
                        request = json.loads(connection.recv_bytes(128 * 1024 * 1024))
                        result = generate(client, request, a.reasoning_budget)
                    except (OSError, ValueError, KeyError, httpx.HTTPError) as error:
                        result = {"error": f"{type(error).__name__}: {error}"}
                    try:
                        connection.send_bytes(json.dumps(result).encode())
                    except OSError:
                        continue


if __name__ == "__main__":
    main()
