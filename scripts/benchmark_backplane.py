#!/usr/bin/env python3
"""Measure the local text decoder without executing tools or synthesizing speech."""

import argparse
import json
import statistics
import sys
import time
from urllib.request import Request, ProxyHandler, build_opener

URL = "http://127.0.0.1:18215/v1/chat/completions"
PROMPT = (
    "Explain the tradeoffs between an append-only event log and a relational "
    "database for a local software engineering agent. Include a compact example "
    "of an event schema and discuss recovery after an interrupted write."
)


def parse_stream(lines, clock=time.monotonic):
    """Use backend token timings when available, never count bytes or chunks as tokens."""
    first = last = None
    timings = {}
    usage = {}
    finish = None
    for raw in lines:
        if not raw.startswith(b"data: "):
            continue
        data = raw[6:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if isinstance(event.get("error"), dict):
            raise RuntimeError(str(event["error"].get("message", "inference failed")))
        if isinstance(event.get("timings"), dict):
            timings.update(event["timings"])
        if isinstance(event.get("usage"), dict):
            usage.update(event["usage"])
        for choice in event.get("choices", ()):
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("delta", {})
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                now = clock()
                if first is None:
                    first = now
                last = now
    return first, last, timings, usage, finish


def sample(opener, max_tokens, *, clock=time.monotonic):
    request = Request(URL, data=json.dumps({
        "model": "phosphor",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode(), headers={"Content-Type": "application/json"}, method="POST")
    start = clock()
    with opener.open(request, timeout=180) as response:
        first, last, timings, usage, finish = parse_stream(response, clock)
    end = clock()
    if finish not in ("stop", "length"):
        raise RuntimeError(f"benchmark did not finish normally: {finish!r}")
    return {
        "first_output_delta_ms": round(1000 * (first - start), 1) if first is not None else None,
        "wall_ms": round(1000 * (end - start), 1),
        "output_stream_span_ms": round(1000 * (last - first), 1) if first is not None else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "backend_decode_tps": timings.get("predicted_per_second"),
        "backend_prefill_tps": timings.get("prompt_per_second"),
        "finish_reason": finish,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=160)
    args = parser.parse_args()
    if not 1 <= args.iterations <= 30 or not 1 <= args.max_tokens <= 4096:
        parser.error("iterations must be 1–30 and max-tokens 1–4096")
    opener = build_opener(ProxyHandler({}))
    print("Text-only benchmark against the current local Phosphor backplane. "
          "Run while voice and dreaming are idle.", file=sys.stderr)
    measurements = []
    for i in range(args.iterations):
        result = sample(opener, args.max_tokens)
        measurements.append(result)
        print(json.dumps({"iteration": i + 1, **result}), flush=True)
    summary = {}
    for key in ("first_output_delta_ms", "wall_ms", "backend_decode_tps", "backend_prefill_tps"):
        values = [m[key] for m in measurements if isinstance(m[key], (int, float))]
        summary[key] = round(statistics.median(values), 2) if values else None
    print(json.dumps({"median": summary, "iterations": len(measurements)}))


if __name__ == "__main__":
    main()
