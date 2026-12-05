"""Smoke test against a running hangar: real engine, real GPU. Not part of the unit tests (they need neither).

  python tests/smoke.py [--url http://127.0.0.1:8081] [--model NAME] [--swap]

Without --model it uses a model that is already up, so it never swaps one out unless you ask: --swap also requests
every other recipe in turn and then the first one again (each start takes tens of seconds). Exits 1 on any failure.
"""
import argparse
import http.client
import json
import sys
import time
from urllib.parse import urlparse

OK, BAD = "ok  ", "FAIL"
failures = 0


def check(cond, what, detail=""):
    global failures
    failures += not cond
    print(f"{OK if cond else BAD} {what}{(': ' + detail) if detail else ''}", flush=True)
    return cond


def request(url, method, path, body=None, headers=None, timeout=600):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    h = {"Host": "127.0.0.1", **(headers or {})}
    if body is not None:
        body = json.dumps(body)
        h["Content-Type"] = "application/json"
    t0 = time.monotonic()
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    first = time.monotonic() - t0
    data = r.read()
    return r, data, first, time.monotonic() - t0


def completion(url, model, stream):
    body = {"model": model, "stream": stream, "max_tokens": 64,
            "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    r, data, first, total = request(url, "POST", "/v1/chat/completions", body)
    text = data.decode(errors="replace")
    kind = "stream" if stream else "plain"
    if not check(r.status == 200, f"{model}: {kind} completion", f"HTTP {r.status} {text[:200]}" if r.status != 200 else
                 f"first byte {first:.2f} s, total {total:.2f} s"):
        return
    if stream:
        check(r.getheader("Content-Type", "").startswith("text/event-stream"), f"{model}: stream is SSE")
        check("[DONE]" in text, f"{model}: stream ends with [DONE]")
        events = [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: {")]
        content = "".join((c.get("delta") or {}).get("content") or "" for e in events for c in e.get("choices", []))
    else:
        content = json.loads(text)["choices"][0]["message"].get("content") or ""
    check("pong" in content.lower(), f"{model}: {kind} answer", repr(content[:80]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model")
    ap.add_argument("--swap", action="store_true", help="also start every other recipe, then the first again")
    a = ap.parse_args()

    r, data, _, _ = request(a.url, "GET", "/health", timeout=10)
    if not check(r.status == 200, "endpoint answers", data.decode()[:200]):
        sys.exit(1)
    up = json.loads(data)["up"]
    r, data, _, _ = request(a.url, "GET", "/v1/models", timeout=10)
    models = [m["id"] for m in json.loads(data)["data"]]
    check(r.status == 200 and models, "model list", ", ".join(models))
    model = a.model or (up[0] if up else models[0])
    check(model in models, f"model {model} has a recipe")

    for headers, what in (({"Host": "evil.example"}, "foreign Host refused"),
                          ({"Origin": "https://evil.example"}, "foreign Origin refused"),
                          ({"Sec-Fetch-Site": "cross-site"}, "cross-site browser request refused")):
        r, _, _, _ = request(a.url, "POST", "/v1/chat/completions", {"model": model}, headers, timeout=10)
        check(r.status == 403, what, f"HTTP {r.status}")

    completion(a.url, model, stream=True)
    completion(a.url, model, stream=False)

    r, data, _, _ = request(a.url, "GET", "/hangar/status", timeout=10)
    st = json.loads(data) if r.status == 200 else {}
    check(model in st.get("up", []), "status shows the model up", json.dumps(st)[:200])
    r, data, _, _ = request(a.url, "GET", "/metrics", timeout=10)
    text = data.decode()
    check(r.status == 200 and f'hangar_requests_total{{model="{model}",status="200"}}' in text, "metrics count it")

    if a.swap:
        for other in [m for m in models if m != model] + [model]:
            completion(a.url, other, stream=True)

    print(f"\n{'all checks passed' if not failures else f'{failures} check(s) failed'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
