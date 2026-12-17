"""`hangar serve`: one OpenAI-compatible endpoint for every recipe, on 127.0.0.1.

A request names a model. If it's up, the request is forwarded (streaming passes straight through). If not, hangar
puts it in a bay: a free GPU if there is one, otherwise it stops the least recently used model that isn't held,
waits for the card to empty, and starts the new one. `hangar hold <model>` protects a model from being swapped out
(e.g. during a long agent run). Requests to a model that's starting wait for it.

A model that served a request in the last HANGAR_MIN_RESIDENCY_S seconds isn't swapped out: the other request gets a
503 saying which model is busy. A watchdog checks every bay: an engine that exited is cleaned up (with anything it
left running) and one whose health check keeps failing is stopped; the next request starts it again. On SIGTERM the
proxy stops accepting connections and lets the requests in progress finish (HANGAR_DRAIN_S), so a restart under
systemd's socket activation drops nothing: new connections wait in the socket until the new process takes them.
"""
import json
import os
import signal
import socket
import threading
import time
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import bays, config, obs, quota

CLIENT_AUTH = {"authorization", "x-api-key"}
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
       "proxy-authenticate", "content-length", "host"}
MAX_BODY = 64 << 20
# A streaming request that waits longer than this for the engine (queued behind other requests on a one-slot engine,
# or behind a model start) gets its 200 and SSE headers now, then a comment line this often until the engine answers.
# Node's fetch gives up after 5 minutes without response headers, and some clients after 5 minutes without a byte.
HEARTBEAT_S = 15.0
MIN_RESIDENCY_S = float(os.environ.get("HANGAR_MIN_RESIDENCY_S", 300))
WATCHDOG_S = float(os.environ.get("HANGAR_WATCHDOG_S", 30))
HEALTH_FAILS = 3                 # failed health checks in a row before the watchdog stops a bay
DRAIN_S = float(os.environ.get("HANGAR_DRAIN_S", 900))
_active = 0                      # requests being handled, for the drain
_active_lock = threading.Lock()
_draining = threading.Event()
_swap = threading.Lock()
_last_used = {}
_inflight = {}
_inflight_lock = threading.Lock()
_stopping = set()
_starting = {}                   # model -> {"profile": name, "started": ts}
_start_errors = {}               # model -> last async start error string
LOCAL = ("127.0.0.1", "localhost", "::1")


def _hosts(extra):
    """Names a request may be addressed to: localhost, plus the exact names in HANGAR_ALLOWED_HOSTS (comma-separated)."""
    return frozenset(LOCAL) | {h.strip().lower() for h in extra.split(",") if h.strip()}


ALLOWED = _hosts(os.environ.get("HANGAR_ALLOWED_HOSTS", ""))


class Turns:
    """First come, first served, for a model whose engine runs one request at a time. A request takes a ticket when it
    arrives and holds its turn until its response has been sent; a request that leaves while it waits still gets its
    turn and passes it on at once. Not a threading.Lock: the turn can be taken and given back on different threads."""

    def __init__(self):
        self.cv = threading.Condition()
        self.next = self.serving = 0
        self.arrived = {}            # ticket -> monotonic time, while it waits

    def ticket(self):
        with self.cv:
            self.next += 1
            self.arrived[self.next - 1] = time.monotonic()
            return self.next - 1

    def wait(self, t):
        with self.cv:
            while self.serving != t:
                self.cv.wait()
            self.arrived.pop(t, None)

    def done(self):
        with self.cv:
            self.arrived.pop(self.serving, None)
            self.serving += 1
            self.cv.notify_all()

    def waiting(self):
        """(requests waiting for their turn, seconds the oldest has waited)."""
        with self.cv:
            ts = [v for k, v in self.arrived.items() if k != self.serving]
            return len(ts), (time.monotonic() - min(ts)) if ts else 0.0


_turns = {}


def turns(name):
    """The model's Turns if its engine is serial, else None."""
    with _inflight_lock:
        if name not in _turns:
            try:
                r = config.recipe(name)
                serial = config.engines()[r.engine].serial
            except (KeyError, config.ConfigError):
                serial = False
            _turns[name] = Turns() if serial else None
        return _turns[name]


def holds():
    p = config.HOME / "holds.json"
    try:
        return set(json.loads(p.read_text()))
    except (OSError, ValueError):
        return set()


def set_hold(name, on):
    h = holds()
    h = (h | {name}) if on else (h - {name})
    p = config.HOME / "holds.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(h)))


def _usable(b):
    return b and b.get("ready", True) and b["recipe"] not in _stopping


def ensure(name, log=print):
    """Make sure `name` is up and healthy, and return its bay. Swaps under a global lock, one at a time.

    Victims are chosen only if stopping them actually makes room, and are marked under the in-flight lock, so a
    request can't slip onto a model that is being stopped: it waits on the swap lock and restarts it instead.
    """
    if _usable(b := bays.bay(name)):
        return b
    with _swap:
        if (b := bays.bay(name)) and not b.get("ready", True):
            b = bays.wait_ready(name)          # being started by `hangar up` in another process
        if _usable(b):
            return b
        r = config.recipe(name)
        if not r.auto_start:
            raise RuntimeError(f"{name} is parked (manual start required): run hangar up {name}")
        if bays.pick_gpus(r) is None:
            held = holds()
            now = time.time()
            with _inflight_lock:
                running = bays.bays()
                recent = {b["recipe"]: now - _last_used.get(b["recipe"], b["started"]) for b in running}
                candidates = [b for b in running if b["recipe"] not in held and not _inflight.get(b["recipe"])
                              and recent[b["recipe"]] >= MIN_RESIDENCY_S]
                candidates.sort(key=lambda b: _last_used.get(b["recipe"], b["started"]))
                victims, free = [], set()
                for v in candidates:
                    victims.append(v)
                    free |= set(v["gpus"])
                    if bays.pick_gpus(r, free=free) is not None:
                        break
                else:
                    why = []
                    for b in running:
                        n = b["recipe"]
                        if n in held:
                            why.append(f"{n} is held (hangar release {n})")
                        elif _inflight.get(n):
                            why.append(f"{n} is answering {_inflight[n]} request(s)")
                        elif recent[n] < MIN_RESIDENCY_S:
                            why.append(f"{n} is in use (last request {recent[n]:.0f} s ago; it can be swapped out "
                                       f"after {MIN_RESIDENCY_S:.0f} s idle)")
                    raise RuntimeError(f"can't fit {name}: " + ("; ".join(why) or "no GPU for it"))
                _stopping.update(v["recipe"] for v in victims)
            try:
                for v in victims:
                    log(f"swap: stopping {v['recipe']} for {name}")
                    obs.event("swap")
                    bays.down(v["recipe"])
            finally:
                with _inflight_lock:
                    _stopping.difference_update(v["recipe"] for v in victims)
        return bays.up(name, log=log)


class _ClientGone(OSError):
    def __init__(self, thread):
        super().__init__("client left while it waited")
        self.thread = thread


def _wants_stream(body):
    try:
        return json.loads(body or b"{}").get("stream") is True
    except (ValueError, AttributeError):
        return False



def _resolve_target(name, obj, body):
    """If recipe name declares prefer_when_up and that bay is up and not stopping, route there."""
    if name not in config.recipe_names():
        return name, body
    target = config.recipe(name).prefer_when_up
    if not target or target == name or target not in config.recipe_names():
        return name, body
    with _inflight_lock:
        if target in _stopping:
            return name, body
    if not _usable(bays.bay(target)):
        return name, body
    return target, json.dumps({**obj, "model": target}).encode()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hangar/0.1"

    def log_message(self, fmt, *args):
        pass

    def handle_one_request(self):
        global _active
        with _active_lock:
            _active += 1
        try:
            super().handle_one_request()
        finally:
            with _active_lock:
                _active -= 1
            if _draining.is_set():
                self.close_connection = True

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _allowed(self):
        """A known Host header (DNS rebinding) and no cross-site browser request, on every verb."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in ALLOWED:
            self._json(403, {"error": "host not allowed"})
            return False
        origin = self.headers.get("Origin")
        if origin and origin.split("//")[-1].rsplit(":", 1)[0].strip("[]").lower() not in ALLOWED:
            self._json(403, {"error": "origin not allowed"})
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._json(403, {"error": "cross-site request"})
            return False
        return True

    def do_GET(self):
        if not self._allowed():
            return
        path = self.path.split("?")[0]
        if path == "/v1/models":
            up = {b["recipe"]: b for b in bays.bays()}
            data = [model_info(n, up) for n in config.recipe_names()]
            return self._json(200, {"object": "list", "data": data})
        if path.startswith("/v1/models/"):
            name = path[len("/v1/models/"):]
            if name not in config.recipe_names():
                return self._json(404, {"error": f"unknown model '{name}'", "models": config.recipe_names()})
            up = {b["recipe"]: b for b in bays.bays()}
            return self._json(200, model_info(name, up))
        if path in ("/health", "/"):
            return self._json(200, {"status": "draining" if _draining.is_set() else "ok",
                                    "up": [b["recipe"] for b in bays.bays()]})
        if path == "/hangar/status":
            return self._json(200, status())
        if path == "/metrics":
            st = status()
            text = obs.metrics(st["up"], {m: (q["waiting"], q["oldest_wait_s"]) for m, q in st["queues"].items()},
                               st["inflight"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)
            return
        # /props etc: pass to the model named in ?model=, or the only one that is up. GET never starts a model.
        q = dict(x.split("=", 1) for x in self.path.partition("?")[2].split("&") if "=" in x)
        up = bays.bays()
        name = q.get("model") or (up[0]["recipe"] if len(up) == 1 else None)
        if not name:
            return self._json(400, {"error": "name a model with ?model= (more than one is up, or none)"})
        self._forward(name, b"", start=False)

    def do_POST(self):
        if not self._allowed():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0:
            return self._json(400, {"error": "bad Content-Length"})
        if n > MAX_BODY:
            return self._json(413, {"error": "body too large"})
        body = self.rfile.read(n)
        try:
            obj = json.loads(body or b"{}")
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            return self._json(400, {"error": "body must be a JSON object with a 'model' field"})
        name = obj.get("model")
        if not name or not isinstance(name, str):
            return self._json(400, {"error": "missing 'model'", "models": config.recipe_names()})
        path = self.path.split("?")[0]
        if path in ("/hangar/up", "/hangar/down", "/hangar/hold", "/hangar/release"):
            return self._control(path, name, obj)
        target, fwd_body = _resolve_target(name, obj, body)
        self._forward(target, fwd_body)

    def _control(self, path, name, obj):
        if name not in config.recipe_names():
            return self._json(404, {"error": f"unknown model '{name}'", "models": config.recipe_names()})
        if path in ("/hangar/hold", "/hangar/release"):
            on = path == "/hangar/hold"
            set_hold(name, on)
            return self._json(200, {"model": name, "held": on})
        if path == "/hangar/up":
            try:
                r = config.recipe(name)
                prof = r.profile(obj.get("profile"))
            except config.ConfigError as e:
                return self._json(400, {"error": str(e)})
            if (b := bays.bay(name)) and b.get("ready", True):
                if b["profile"] == prof.name:
                    return self._json(200, {"model": name, "state": "up", "profile": b["profile"]})
                return self._json(409, {"error": f"{name} is already up with profile {b['profile']}; stop it first"})
            with _inflight_lock:
                if name in _starting:
                    return self._json(202, {"model": name, "state": "starting", "profile": _starting[name]["profile"]})
                _starting[name] = {"profile": prof.name, "started": time.time()}
                _start_errors.pop(name, None)

            def run_up():
                try:
                    bays.up(name, prof.name, log=lambda m: print(time.strftime("%T"), m, flush=True))
                except Exception as e:  # noqa: BLE001
                    with _inflight_lock:
                        _start_errors[name] = str(e)
                    print(f"{time.strftime('%T')} up failed ({name}): {e}", flush=True)
                finally:
                    with _inflight_lock:
                        _starting.pop(name, None)
                    if r.gpus == 0:
                        quota.refresh_async(force=True)

            threading.Thread(target=run_up, daemon=True).start()
            return self._json(202, {"model": name, "state": "starting", "profile": prof.name})
        if path == "/hangar/down":
            with _inflight_lock:
                if name in _stopping:
                    return self._json(202, {"model": name, "state": "stopping"})
                if not bays.bay(name) and name not in _starting:
                    return self._json(200, {"model": name, "state": "parked", "stopped": False})
                _stopping.add(name)

            def run_down():
                try:
                    bays.down(name)
                finally:
                    with _inflight_lock:
                        _stopping.discard(name)
                    quota.refresh_async(force=True)

            threading.Thread(target=run_down, daemon=True).start()
            return self._json(202, {"model": name, "state": "stopping"})

    def _chunk(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _sse_error(self, code, message):
        """An error after the 200 and SSE headers went out: the OpenAI clients raise on a data event with "error"."""
        ev = {"error": {"message": message, "type": "hangar_error", "code": code}}
        self._chunk(b"data: " + json.dumps(ev).encode() + b"\n\n")
        self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")

    def _open(self, name, body, start, turn=None, gone=lambda: False, rec=None):
        """Start the model if needed and send the request on: ((response, connection), None) or (None, (code, json)).
        With a turn (queue, ticket), first wait for it. A client that left (gone()) is not sent on."""
        if turn:
            t0 = time.monotonic()
            turn[0].wait(turn[1])
            if rec is not None:
                rec["wait_s"] = round(time.monotonic() - t0, 3)
        if gone():
            return None, (499, {"error": "the client left while it waited"})
        try:
            if start:
                b = ensure(name, log=lambda m: print(time.strftime("%T"), m, flush=True))
            elif not _usable(b := bays.bay(name)):
                return None, (409, {"error": f"{name} is not up (GET never starts a model)"})
        except Exception as e:  # noqa: BLE001 - report swap/start failures to the client
            return None, (503, {"error": str(e)})
        _last_used[name] = time.time()
        conn = http.client.HTTPConnection("127.0.0.1", b["port"], timeout=3600)
        # The client's own key never reaches the engine: drop it in any spelling (Node sends lowercase
        # `authorization`, Anthropic clients `x-api-key`), then add the bay's.
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP | CLIENT_AUTH}
        if b.get("key"):
            headers["Authorization"] = f"Bearer {b['key']}"
        try:
            conn.request(self.command, self.path, body=body or None, headers=headers)
            return (conn.getresponse(), conn), None
        except OSError as e:
            conn.close()
            return None, (502, {"error": f"{name}: {e}"})

    def _open_with_heartbeat(self, name, body, start, turn=None, rec=None):
        """_open for a streaming request. If the engine hasn't answered in HEARTBEAT_S, send the 200 and SSE headers and
        a comment line every HEARTBEAT_S while it waits. Returns (opened, error, headers_sent)."""
        box = {}

        def run():
            r = self._open(name, body, start, turn, gone=lambda: box.get("gone", False), rec=rec)
            with lock:
                box["r"] = r
                if box.get("gone") and r[0]:       # the client left while it waited: don't keep the engine busy
                    r[0][1].close()

        lock = threading.Lock()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(HEARTBEAT_S)
        if not t.is_alive():
            return (*box["r"], False, None)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while t.is_alive():
                self._chunk(b": hangar: waiting for the model\n\n")
                t.join(HEARTBEAT_S)
        except OSError:
            with lock:
                box["gone"] = True
                if box.get("r") and box["r"][0]:
                    box["r"][0][1].close()
            raise _ClientGone(t) from None
        return (*box["r"], True, None)

    def _forward(self, name, body, start=True):
        if name not in config.recipe_names():
            return self._json(404, {"error": f"unknown model '{name}'", "models": config.recipe_names()})
        with _inflight_lock:
            _inflight[name] = _inflight.get(name, 0) + 1
        sent = False
        q = turns(name) if start else None      # GETs (/props) don't run inference: they don't queue
        turn = (q, q.ticket()) if q else None
        waiter = None
        stream = start and _wants_stream(body)
        t0 = time.monotonic()
        rec = {"model": name, "path": self.path.split("?")[0], "stream": stream, "status": 0, "wait_s": None,
               "ttfb_s": None, "duration_s": None, "bytes": 0}
        tail = b""
        try:
            if stream:
                opened, err, sent, waiter = self._open_with_heartbeat(name, body, start, turn, rec)
            else:
                opened, err = self._open(name, body, start, turn, rec=rec)
            if err:
                rec["status"] = err[0]
                if sent:
                    return self._sse_error(err[0], err[1]["error"])
                return self._json(*err)
            resp, conn = opened
            rec["status"] = resp.status
            rec["ttfb_s"] = round(time.monotonic() - t0, 3)
            if sent and resp.status != 200:    # the engine refused it after the 200 went out
                detail = resp.read().decode(errors="replace")[:2000]
                conn.close()
                return self._sse_error(resp.status, detail or f"engine answered {resp.status}")
            if not sent:
                self.send_response(resp.status)
                sent = True
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
            while chunk := resp.read1(65536):
                self._chunk(chunk)
                rec["bytes"] += len(chunk)
                tail = (tail + chunk)[-8192:]
            conn.close()
            if start:                # logged before the last chunk, so a client that has its answer finds the line
                rec["duration_s"] = round(time.monotonic() - t0, 3)
                if u := obs.usage(tail):
                    rec["usage"] = u
                obs.record(rec)
                rec["logged"] = True
            self.wfile.write(b"0\r\n\r\n")
        except _ClientGone as e:     # left while it waited: its turn passes on once the waiting thread has run
            self.close_connection = True
            waiter = e.thread
            rec["status"] = 499
        except OSError:
            if sent:                 # engine or client went away mid-stream: end the response
                self.close_connection = True
            rec["status"] = rec["status"] if rec["bytes"] else 499
            rec["error"] = "connection closed mid-response"
        finally:
            if turn:
                if waiter is not None:
                    threading.Thread(target=lambda: (waiter.join(), q.done()), daemon=True).start()
                else:
                    q.done()
            with _inflight_lock:
                if _inflight.get(name):
                    _inflight[name] -= 1
            _last_used[name] = time.time()
            if start and not rec.get("logged"):
                rec["duration_s"] = round(time.monotonic() - t0, 3)
                if u := obs.usage(tail):
                    rec["usage"] = u
                obs.record(rec)


def model_info(name, up=None):
    """OpenAI /v1/models entry enriched with active/default context length, capabilities, and sampling defaults."""
    up = {b["recipe"]: b for b in bays.bays()} if up is None else up
    b = up.get(name)
    entry = {"id": name, "object": "model", "owned_by": "hangar", "status": "up" if b else "parked"}
    try:
        r = config.recipe(name)
    except config.ConfigError:
        return entry
    ctx = b["ctx"] if b else r.profile().ctx
    entry["context_length"] = ctx
    entry["max_model_len"] = ctx
    if r.max_completion_tokens > 0:
        entry["max_completion_tokens"] = r.max_completion_tokens
    if r.capabilities:
        entry["capabilities"] = list(r.capabilities)
    if r.default_parameters:
        entry["default_parameters"] = dict(r.default_parameters)
    if r.mode_parameters:
        entry["mode_parameters"] = {k: dict(v) for k, v in r.mode_parameters.items()}
    return entry


def status():
    """What the running proxy is doing: models up, requests in progress, queues on serial engines, per-model state."""
    with _inflight_lock:
        inflight = {m: n for m, n in _inflight.items() if n}
        qs = {m: q for m, q in _turns.items() if q}
        starting = dict(_starting)
        stopping = set(_stopping)
        errors = dict(_start_errors)
    queues = {}
    for m, q in qs.items():
        n, oldest = q.waiting()
        queues[m] = {"waiting": n, "oldest_wait_s": round(oldest, 1)}
    running = {b["recipe"]: b for b in bays.bays()}
    up = [n for n, b in running.items() if b.get("ready", True)]
    held = holds()
    now = time.time()
    models = {}
    for n in config.recipe_names():
        try:
            r = config.recipe(n)
        except config.ConfigError:
            continue
        b = running.get(n)
        if n in stopping:
            st = "stopping"
        elif n in starting or (b and not b.get("ready", True)):
            st = "starting"
        elif b:
            st = "up"
        else:
            st = "parked"
        started_ts = b["started"] if b else (starting[n]["started"] if n in starting else None)
        last_ts = _last_used.get(n, b["started"]) if b else None
        models[n] = {
            "state": st,
            "location": "gpu" if r.gpus > 0 else "remote",
            "gpus": b["gpus"] if b else [],
            "profile": b["profile"] if b else (starting[n]["profile"] if n in starting else None),
            "profiles": list(r.profiles),
            "inflight": inflight.get(n, 0),
            "waiting": queues.get(n, {}).get("waiting", 0),
            "held": n in held,
            "uptime_s": round(now - started_ts) if started_ts else 0,
            "idle_s": round(now - last_ts) if (b and b.get("ready", True) and last_ts) else 0,
            "idle_timeout_s": r.idle_timeout_s,
            "max_uptime_s": r.max_uptime_s,
            "auto_start": r.auto_start,
            "prefer_when_up": r.prefer_when_up or None,
            "routed_to": (r.prefer_when_up if (r.prefer_when_up and r.prefer_when_up in up and r.prefer_when_up not in stopping) else None),
            "error": errors.get(n),
        }
    out = {"up": up, "inflight": inflight, "queues": queues, "draining": _draining.is_set(),
           "uptime_s": round(now - obs.STARTED), "held": sorted(held), "models": models}
    if any(m["location"] == "remote" for m in models.values()):
        cq = quota.snapshot()
        if cq is not None:
            out["colab_quota"] = cq
    return out


def watchdog_round(fails, log=print):
    """One watchdog pass: clean up bays whose engine exited (and anything it left running, which would keep the GPU
    busy), and stop bays whose health check failed HEALTH_FAILS times in a row. The next request starts them again."""
    for b in bays.states():
        n = b["recipe"]
        if n in _stopping:
            continue
        if not bays.is_alive(b):
            log(f"{time.strftime('%T')} watchdog: {n} exited; cleaned up, the next request starts it")
            obs.event("watchdog_exited")
            bays.reap(b)
            fails.pop(n, None)
            continue
        if not b.get("ready"):
            try:
                r = config.recipe(n)
            except config.ConfigError:
                r = None
            elapsed = time.time() - b.get("started", 0)
            if r and r.start_timeout_s > 0 and elapsed >= r.start_timeout_s:
                log(f"{time.strftime('%T')} watchdog: {n} stuck starting for {elapsed:.0f}s (>= {r.start_timeout_s}s); stopping it")
                obs.event("watchdog_start_timeout")
                with _inflight_lock:
                    _start_errors[n] = f"{n} did not become ready within {r.start_timeout_s}s"
                    _starting.pop(n, None)
                bays.down(n)
                fails.pop(n, None)
            continue
        try:
            r = config.recipe(n)
        except config.ConfigError:
            r = None
        if r and (r.idle_timeout_s > 0 or r.max_uptime_s > 0) and n not in holds():
            now = time.time()
            idle_s = now - _last_used.get(n, b["started"])
            uptime_s = now - b["started"]
            reason = None
            if r.idle_timeout_s > 0 and idle_s >= r.idle_timeout_s:
                reason = ("watchdog_idle", f"idle for {idle_s:.0f}s (>= {r.idle_timeout_s}s)")
            elif r.max_uptime_s > 0 and uptime_s >= r.max_uptime_s:
                reason = ("watchdog_max_uptime", f"reached max uptime {uptime_s:.0f}s (>= {r.max_uptime_s}s)")
            if reason and _swap.acquire(timeout=1):
                try:
                    if not _inflight.get(n) and n not in holds():
                        log(f"{time.strftime('%T')} watchdog: {n} {reason[1]}; stopping it")
                        obs.event(reason[0])
                        bays.down(n)
                        fails.pop(n, None)
                        continue
                finally:
                    _swap.release()
        if bays.healthy(b):
            fails.pop(n, None)
            continue
        fails[n] = fails.get(n, 0) + 1
        if fails[n] >= HEALTH_FAILS and _swap.acquire(timeout=1):
            try:
                if not _inflight.get(n):
                    log(f"{time.strftime('%T')} watchdog: {n} failed {fails[n]} health checks in a row; stopping it, "
                        "the next request starts it")
                    obs.event("watchdog_stopped")
                    bays.down(n)
                    fails.pop(n, None)
            finally:
                _swap.release()


def watchdog(stop, log=print):
    fails = {}
    while not stop.wait(WATCHDOG_S):
        try:
            watchdog_round(fails, log)
        except Exception as e:  # noqa: BLE001 - the watchdog must keep running
            log(f"{time.strftime('%T')} watchdog: {e}")


def _listener(host, port):
    """The listening socket: systemd's (socket activation: it outlives restarts) or our own."""
    if os.environ.get("LISTEN_PID") == str(os.getpid()) and int(os.environ.get("LISTEN_FDS", 0)) >= 1:
        sock = socket.socket(fileno=3)
        addr = sock.getsockname()[0]
        if addr not in ("127.0.0.1", "::1"):
            raise SystemExit(f"hangar only serves on localhost; the systemd socket listens on {addr}")
        return sock, True
    srv = ThreadingHTTPServer((host, port), Handler)
    return srv.socket, False


def serve(port=8081, host="127.0.0.1"):
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise SystemExit("hangar only binds to localhost; use an SSH tunnel to reach it from another machine")
    sock, activated = _listener(host, port)
    srv = ThreadingHTTPServer(sock.getsockname()[:2], Handler, bind_and_activate=False)
    srv.socket.close()
    srv.socket = sock
    srv.daemon_threads = True
    port = sock.getsockname()[1]
    (config.HOME / "serve.json").parent.mkdir(parents=True, exist_ok=True)
    (config.HOME / "serve.json").write_text(json.dumps({"port": port, "pid": os.getpid()}))
    stop = threading.Event()

    def on_signal(*_):
        if not _draining.is_set():
            _draining.set()
            threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_signal)
    threading.Thread(target=watchdog, args=(stop,), daemon=True).start()
    print(f"hangar on http://{host}:{port}/v1{' (systemd socket)' if activated else ''}  "
          f"models: {', '.join(config.recipe_names())}", flush=True)
    srv.serve_forever()
    stop.set()
    srv.server_close()           # our copy of the socket: under systemd, new connections now wait for the next process
    deadline = time.monotonic() + DRAIN_S
    while time.monotonic() < deadline:
        with _active_lock:
            n = _active
        if not n:
            break
        print(f"{time.strftime('%T')} draining: {n} request(s) still running", flush=True)
        time.sleep(min(5.0, max(0.1, deadline - time.monotonic())))
    print(f"{time.strftime('%T')} stopped", flush=True)
