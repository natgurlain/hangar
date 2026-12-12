"""Concurrent decode bench: B parallel requests at once, aggregate and per-user tok/s.

  B=8 python tools/bench_concurrent.py [BASE_URL]     # default http://127.0.0.1:18081
  BENCH_MODEL=silex-nvfp4-1gpu B=16 python tools/bench_concurrent.py http://127.0.0.1:7131

Fires B coding requests at once (streaming, 384 tokens, greedy, thinking off) and reports the aggregate decode rate
across all streams plus the per-user rate. This is the dimension where engines differ: a serial engine (hangar+strata)
keeps the aggregate near the single-stream rate — requests take turns — while a batching engine (silex) should scale
the aggregate with B. Per-request rates include each request's queue wait, so for a serial engine they read low; the
aggregate is the honest number.
"""
import json
import os
import sys
import threading
import time
import uuid

import requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18081").rstrip("/")
MODEL = os.environ.get("BENCH_MODEL", "qwen4-35b-a3b")
B = int(os.environ.get("B", "8"))
GEN = int(os.environ.get("GEN", "384"))
PROMPT = ("Write a Python implementation of a thread-safe LRU cache with per-entry monotonic TTL, "
          "singleflight stampede protection, and a unittest suite. Output only the code.")


def one(idx, out):
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"Request id: {uuid.uuid4().hex}\n\n{PROMPT}"}],
            "max_tokens": GEN, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    n = 0
    last = None
    try:
        with requests.post(BASE + "/v1/chat/completions", json=body, stream=True, timeout=1800) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                if ev.get("usage"):
                    n = ev["usage"].get("completion_tokens") or n
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    if (d.get("content") or "") or (d.get("reasoning_content") or ""):
                        last = time.perf_counter()
    except Exception as e:  # noqa: BLE001 - report, don't crash the round
        out[idx] = {"error": str(e)[:200]}
        return
    out[idx] = {"tokens": n, "wall": round(last - t0, 2) if last else None}


def main():
    out = [None] * B
    ths = [threading.Thread(target=one, args=(i, out), daemon=True) for i in range(B)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    toks = sum(r.get("tokens") or 0 for r in out if r)
    errs = [r["error"] for r in out if r and r.get("error")]
    print(f"B={B} on {MODEL}: {toks} tokens in {wall:.1f}s wall -> aggregate {toks / wall:.1f} tok/s, "
          f"per-user {toks / B / wall:.1f} tok/s")
    rates = [round(r["tokens"] / r["wall"], 1) for r in out if r and r.get("wall")]
    if rates:
        print("per-request tok/s (incl. queue wait):", rates)
    if errs:
        print(f"errors: {len(errs)}/{B}, first: {errs[0][:150]}")


if __name__ == "__main__":
    main()