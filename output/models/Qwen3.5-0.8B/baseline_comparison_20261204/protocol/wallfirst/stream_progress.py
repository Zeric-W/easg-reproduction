"""Observe token counts for deadline-limited inference, keeping native reasoning separate from actions."""
import json
from pathlib import Path
import time

from bridge import MODEL, SAMPLING


def stream(client, request, case):
    begin=time.monotonic()
    deadline=float((case/"deadline_monotonic.txt").read_text())
    step=request["step_index"]
    path=case/f"step_{step:03d}"/"generation_progress.json"
    draft=path.with_suffix(".tmp")
    counts=dict(step=step, observed_token_ids=0, reasoning_chars=0, final_chars=0)
    saved=0
    last=None
    def save(status):
        nonlocal saved
        now=time.monotonic()
        data=dict(counts,status=status,observed_s=now-begin,
                  last_emission_s=last-begin if last is not None else None,
                  finish_reason=finish)
        draft.write_text(json.dumps(data)+"\n")
        draft.replace(path)
        saved=now
    payload=dict(model=MODEL,messages=request["messages"],max_tokens=request["max_tokens"],
                 seed=41+step,chat_template_kwargs={"enable_thinking":True},stream=True,
                 stream_options={"include_usage":True},return_token_ids=True,**SAMPLING)
    parts=[]
    finish=None
    usage=None
    save("waiting")
    with client.stream("POST","/v1/chat/completions",json=payload) as response:
        if response.is_error:
            raise RuntimeError(f"HTTP {response.status_code} {response.read()[:500]!r}")
        for line in response.iter_lines():
            now=time.monotonic()
            if now>=deadline:
                save("wall_deadline")
                raise TimeoutError("Isaac trial reached its wall deadline")
            if not line.startswith("data: ") or line=="data: [DONE]":
                continue
            ev=json.loads(line[6:])
            if "error" in ev:
                raise RuntimeError(str(ev["error"])[:400])
            usage=ev.get("usage") or usage
            for item in ev.get("choices",[]):
                ids=item.get("token_ids") or []
                counts["observed_token_ids"]+=len(ids)
                delta=item["delta"]
                thought=delta.get("reasoning") or delta.get("reasoning_content") or ""
                content=delta.get("content") or ""
                counts["reasoning_chars"]+=len(thought)
                counts["final_chars"]+=len(content)
                if content:
                    parts.append(content)
                if ids or thought or content:
                    last=now
                finish=item.get("finish_reason") or finish
            if now-saved>=1:
                save("generating")
    if not usage or not finish:
        raise RuntimeError("Incomplete inference stream before the wall deadline")
    if counts["observed_token_ids"] != usage["completion_tokens"]:
        raise RuntimeError(f"Server and streamed token totals differ at step {step}: {counts['observed_token_ids']} vs {usage['completion_tokens']}")
    content="".join(parts).strip()
    usage.update(request_s=time.monotonic()-begin,has_final_text=bool(content),
                 finish_reason=finish,reasoning_chars=counts["reasoning_chars"],enable_thinking=True)
    save("completed")
    return dict(content=content,finish_reason=finish,usage=usage,reasoning_complete=bool(content),backend="vllm_bf16_thinking")
