#!/usr/bin/env python3
"""OpenAI-compatible smoke test for Muse-Glimmer-1.5-30B HyperFlare."""

import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def stream_chat(base_url, headers, body):
    request = Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={**headers, "Content-Type": "application/json"},
    )
    content, reasoning, finish_reason, usage, done = [], [], None, None, False
    with urlopen(request, timeout=120) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("Expected text/event-stream response")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            frame = json.loads(payload)
            if "error" in frame:
                raise ValueError(f"Stream error: {frame['error']}")
            if frame.get("usage"):
                usage = frame["usage"]
            for choice in frame.get("choices", []):
                delta = choice.get("delta", {})
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                finish_reason = choice.get("finish_reason") or finish_reason
    return "".join(content).strip(), "".join(reasoning).strip(), finish_reason, done, usage


def smoke(base_url, model):
    headers = {}
    key_file = os.environ.get("FLARE_API_KEY_FILE")
    if key_file:
        headers["Authorization"] = "Bearer " + Path(key_file).read_text().strip()

    with urlopen(Request(base_url + "/v1/models", headers=headers), timeout=10) as response:
        models = json.load(response)["data"]
    served = next((entry for entry in models if entry["id"] == model), None)
    if served is None:
        raise ValueError(f"Expected model {model}, available: {[entry['id'] for entry in models]}")
    print("MODEL:", json.dumps(served, ensure_ascii=False), flush=True)

    # 1. Low-reasoning arithmetic check
    body1 = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with only the number: 17 + 25 = ?"}],
        "reasoning_effort": "low",
        "temperature": 0,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ans1, _, fin1, done1, usage1 = stream_chat(base_url, headers, body1)
    if not done1 or fin1 != "stop" or ans1.rstrip("。.") != "42":
        raise ValueError(f"Unexpected result (low): ans={ans1!r}, fin={fin1}, done={done1}")
    print(f"CHECK 1 (reasoning_effort=low): PASS | answer={ans1!r} | usage={usage1}", flush=True)

    # 2. Check enable_thinking=false behavior (note: official template accepts low/medium/high/xhigh)
    body2 = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with only the number: 19 + 23 = ?"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ans2, reas2, fin2, _, usage2 = stream_chat(base_url, headers, body2)
    print(
        f"CHECK 2 (enable_thinking=false): ans={ans2!r} | reasoning_len={len(reas2)} | fin={fin2} | usage={usage2}",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: smoke.py BASE_URL MODEL")
    try:
        smoke(*sys.argv[1:])
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
