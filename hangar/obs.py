"""What the proxy did: one JSON line per request in $HANGAR_HOME/requests.jsonl, and counters for /metrics.

Nothing from a request's content is kept: only its model, timings, status, sizes and the token counts the engine
reports in its `usage` block.
"""
import json
import re
import threading
import time

from . import config

_lock = threading.Lock()
_counts = {}            # (model, status) -> requests
_tokens = {}            # (model, kind) -> tokens, kind: prompt | cached | completion
_wait = {}              # model -> [sum of seconds waiting for a turn, requests]
_events = {}            # name -> count: swaps, watchdog restarts
STARTED = time.time()
LOG_MAX_BYTES = 64 << 20  # the log is rotated to requests.jsonl.1 past this size

_NUM = r'"%s"\s*:\s*(\d+)'


def usage(tail):
    """Token counts from the last `usage` block in the tail of a response (OpenAI or Anthropic field names)."""
    i = tail.rfind(b'"usage"')
    if i < 0:
        return {}
    s = tail[i:i + 2000].decode(errors="replace")
    out = {}
    for key, names in (("prompt", ("prompt_tokens", "input_tokens")),
                       ("completion", ("completion_tokens", "output_tokens")),
                       ("cached", ("cached_tokens", "cache_read_input_tokens"))):
        for n in names:
            if m := re.search(_NUM % n, s):
                out[key] = int(m.group(1))
                break
    return out


def event(name):
    with _lock:
        _events[name] = _events.get(name, 0) + 1


def record(rec):
    """rec: model, path, stream, status, wait_s, ttfb_s, duration_s, bytes, usage."""
    m, st = rec["model"], rec["status"]
    with _lock:
        _counts[(m, st)] = _counts.get((m, st), 0) + 1
        if rec.get("wait_s") is not None:
            w = _wait.setdefault(m, [0.0, 0])
            w[0] += rec["wait_s"]
            w[1] += 1
        for k, v in (rec.get("usage") or {}).items():
            _tokens[(m, k)] = _tokens.get((m, k), 0) + v
        line = json.dumps({"time": time.strftime("%FT%T%z"), **rec}, separators=(",", ":")) + "\n"
        p = config.HOME / "requests.jsonl"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists() and p.stat().st_size > LOG_MAX_BYTES:
                p.replace(p.with_name("requests.jsonl.1"))
            with open(p, "a") as f:
                f.write(line)
        except OSError:
            pass


def metrics(up, queues, inflight):
    """Prometheus text. up: models with a bay; queues: model -> (waiting, oldest wait s); inflight: model -> n."""
    out = []

    def fam(name, kind, help_, rows):
        out.append(f"# HELP {name} {help_}")
        out.append(f"# TYPE {name} {kind}")
        for labels, v in rows:
            lab = ",".join(f'{k}="{x}"' for k, x in labels.items())
            out.append(f"{name}{{{lab}}} {v}" if lab else f"{name} {v}")

    with _lock:
        fam("hangar_requests_total", "counter", "Requests answered, by model and HTTP status.",
            [({"model": m, "status": s}, n) for (m, s), n in sorted(_counts.items())])
        fam("hangar_tokens_total", "counter", "Tokens the engines reported: prompt, cached (part of prompt), completion.",
            [({"model": m, "kind": k}, n) for (m, k), n in sorted(_tokens.items())])
        fam("hangar_turn_wait_seconds_sum", "counter", "Seconds requests waited for their turn on a serial engine.",
            [({"model": m}, round(w[0], 3)) for m, w in sorted(_wait.items())])
        fam("hangar_turn_wait_seconds_count", "counter", "Requests that waited for a turn.",
            [({"model": m}, w[1]) for m, w in sorted(_wait.items())])
        fam("hangar_events_total", "counter", "Swaps and watchdog actions.",
            [({"event": e}, n) for e, n in sorted(_events.items())])
    fam("hangar_queue_waiting", "gauge", "Requests waiting for their turn.",
        [({"model": m}, q[0]) for m, q in sorted(queues.items())])
    fam("hangar_queue_oldest_wait_seconds", "gauge", "How long the oldest waiting request has waited.",
        [({"model": m}, round(q[1], 1)) for m, q in sorted(queues.items())])
    fam("hangar_inflight", "gauge", "Requests in progress, waiting ones included.",
        [({"model": m}, n) for m, n in sorted(inflight.items())])
    fam("hangar_model_up", "gauge", "1 for each model with a running bay.",
        [({"model": m}, 1) for m in sorted(up)])
    fam("hangar_uptime_seconds", "gauge", "Seconds since this hangar serve started.", [({}, round(time.time() - STARTED))])
    return "\n".join(out) + "\n"
