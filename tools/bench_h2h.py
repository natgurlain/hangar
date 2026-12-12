"""Head-to-head decode bench for qwen4 through the live hangar endpoint.

  python tools/bench_h2h.py [BASE_URL]     # default http://127.0.0.1:18081
  REPS=5 python tools/bench_h2h.py

Set BENCH_MODEL / BENCH_OUT to bench another server with the same protocol (e.g. the Silex trial).

The four workloads of ~/llm-bench/h2h.py (new code, doc edit, code copy, prose), so results stay comparable with
the old runs: greedy (temperature 0), thinking off, 384 new tokens, a cold prompt every time (a random request id
at the very start of the message defeats prefix caching). `top_k` is left out on purpose: this engine's API may not
take it, and temperature 0 is greedy anyway. Appends JSON lines to ~/llm-bench/h2h_qwen4_results.jsonl and prints
the median decode tok/s per prompt. Thinking off is the chat_template_kwargs the smoke test uses.
"""
import json
import os
import pathlib
import statistics
import sys
import time
import uuid

import requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18081").rstrip("/")
MODEL = os.environ.get("BENCH_MODEL", "qwen4-35b-a3b")
GEN, REPS = 384, int(os.environ.get("REPS", 3))
BENCH = pathlib.Path.home() / "llm-bench"
OUT = BENCH / os.environ.get("BENCH_OUT", "h2h_qwen4_results.jsonl")

DOC = (BENCH / "maya-inkling-mini/README.md").read_text()
DOC = DOC[DOC.find("## Why it's faster"):][:2300]
CODE = (pathlib.Path(requests.__file__).parent / "sessions.py").read_text()
CODE = CODE[CODE.find("def merge_setting"):][:1900]

PROMPTS = {
    "new_code": "Write a Python command-line tool that watches a directory and prints a line for every file that is "
                "created, modified or deleted, with timestamps and a --recursive flag. Output only the code.",
    "edit_doc": "Edit the document below: replace every 'tok/s' with 'tokens per second' and fix any typos. "
                "Return the complete edited document and nothing else.\n\n" + DOC,
    "copy_code": "Repeat the following code exactly, character for character, in one code block.\n\n```python\n"
                + CODE + "\n```",
    "prose": "Write a long short story about a lighthouse keeper who finds a message in a bottle.",
}


def request(prompt):
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"Request id: {uuid.uuid4().hex}\n\n{prompt}"}],
            "max_tokens": GEN, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    first = last = None
    n_chunks = 0
    usage = None
    text = []
    with requests.post(BASE + "/v1/chat/completions", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    n_chunks += 1
                    text.append(piece)
    n = (usage or {}).get("completion_tokens") or n_chunks
    return dict(ttft_s=round(first - t0, 3), gen_tokens=n,
                decode_tps=round((n - 1) / (last - first), 1) if last and last > first else None,
                prompt_tokens=(usage or {}).get("prompt_tokens"), sample=("".join(text))[:120])


def main():
    results = {}
    for name, prompt in PROMPTS.items():
        tps = []
        for i in range(REPS):
            r = request(prompt)
            r.update(prompt=name, rep=i, ts=time.strftime("%F %T"))
            with open(OUT, "a") as f:
                f.write(json.dumps(r) + "\n")
            if r["decode_tps"]:
                tps.append(r["decode_tps"])
            print(f"{name} rep{i}: {r['decode_tps']} tok/s (ttft {r['ttft_s']} s)", flush=True)
        if tps:
            results[name] = statistics.median(tps)
    print("\nmedians:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
