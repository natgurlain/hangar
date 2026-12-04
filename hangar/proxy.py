"""`hangar serve`: one OpenAI-compatible endpoint for every recipe, on 127.0.0.1.

A request names a model. If it's up, the request is forwarded (streaming passes straight through). If not, hangar
puts it in a bay: a free GPU if there is one, otherwise it stops the least recently used model that isn't held,
waits for the card to empty, and starts the new one. `hangar hold <model>` protects a model from being swapped out
(e.g. during a long agent run). Requests to a model that's starting wait for it.
"""
import json
import threading
import time
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import bays, config

CLIENT_AUTH = {"authorization", "x-api-key"}
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
       "proxy-authenticate", "content-length", "host"}
MAX_BODY = 64 << 20
# A streaming request that waits longer than this for the engine (queued behind other requests on a one-slot engine,
# or behind a model start) gets its 200 and SSE headers now, then a comment line this often until the engine answers.
# Node's fetch gives up after 5 minutes without response headers, and some clients after 5 minutes without a byte.
HEARTBEAT_S = 15.0
_swap = threading.Lock()
_last_used = {}
_inflight = {}
_inflight_lock = threading.Lock()
_stopping = set()
LOCAL = ("127.0.0.1", "localhost", "::1")


class Turns:
    """First come, first served, for a model whose engine runs one request at a time. A request takes a ticket when it
    arrives and holds its turn until its response has been sent; a request that leaves while it waits still gets its
    turn and passes it on at once. Not a threading.Lock: the turn can be taken and given back on different threads."""

    def __init__(self):
        self.cv = threading.Condition()
        self.next = self.serving = 0

    def ticket(self):
        with self.cv:
            self.next += 1
            return self.next - 1

    def wait(self, t):
        with self.cv:
            while self.serving != t:
                self.cv.wait()

    def done(self):
        with self.cv:
            self.serving += 1
            self.cv.notify_all()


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
        if bays.pick_gpus(r) is None:
            held = holds()
            with _inflight_lock:
                candidates = [b for b in bays.bays()
                              if b["recipe"] not in held and not _inflight.get(b["recipe"])]
                candidates.sort(key=lambda b: _last_used.get(b["recipe"], b["started"]))
                victims, free = [], set()
                for v in candidates:
                    victims.append(v)
                    free |= set(v["gpus"])
                    if bays.pick_gpus(r, free=free) is not None:
                        break
                else:
                    raise RuntimeError(f"can't fit {name}: held or busy: "
                                       f"{', '.join(b['recipe'] for b in bays.bays()) or 'none'}")
                _stopping.update(v["recipe"] for v in victims)
            try:
                for v in victims:
                    log(f"swap: stopping {v['recipe']} for {name}")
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


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hangar/0.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _allowed(self):
        """Localhost Host header (DNS rebinding) and no cross-site browser request, on every verb."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in LOCAL:
            self._json(403, {"error": "host not allowed"})
            return False
        origin = self.headers.get("Origin")
        if origin and origin.split("//")[-1].rsplit(":", 1)[0].strip("[]") not in LOCAL:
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
            data = [{"id": n, "object": "model", "owned_by": "hangar",
                     "status": "up" if n in up else "parked"} for n in config.recipe_names()]
            return self._json(200, {"object": "list", "data": data})
        if path in ("/health", "/"):
            return self._json(200, {"status": "ok", "up": [b["recipe"] for b in bays.bays()]})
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
        self._forward(name, body)

    def _chunk(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _sse_error(self, code, message):
        """An error after the 200 and SSE headers went out: the OpenAI clients raise on a data event with "error"."""
        ev = {"error": {"message": message, "type": "hangar_error", "code": code}}
        self._chunk(b"data: " + json.dumps(ev).encode() + b"\n\n")
        self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")

    def _open(self, name, body, start, turn=None, gone=lambda: False):
        """Start the model if needed and send the request on: ((response, connection), None) or (None, (code, json)).
        With a turn (queue, ticket), first wait for it. A client that left (gone()) is not sent on."""
        if turn:
            turn[0].wait(turn[1])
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

    def _open_with_heartbeat(self, name, body, start, turn=None):
        """_open for a streaming request. If the engine hasn't answered in HEARTBEAT_S, send the 200 and SSE headers and
        a comment line every HEARTBEAT_S while it waits. Returns (opened, error, headers_sent)."""
        box = {}

        def run():
            r = self._open(name, body, start, turn, gone=lambda: box.get("gone", False))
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
        try:
            if start and _wants_stream(body):
                opened, err, sent, waiter = self._open_with_heartbeat(name, body, start, turn)
            else:
                opened, err = self._open(name, body, start, turn)
            if err:
                if sent:
                    return self._sse_error(err[0], err[1]["error"])
                return self._json(*err)
            resp, conn = opened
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
            self.wfile.write(b"0\r\n\r\n")
            conn.close()
        except _ClientGone as e:     # left while it waited: its turn passes on once the waiting thread has run
            self.close_connection = True
            waiter = e.thread
        except OSError:
            if sent:                 # engine or client went away mid-stream: end the response
                self.close_connection = True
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

def serve(port=8081, host="127.0.0.1"):
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise SystemExit("hangar only binds to localhost; use an SSH tunnel to reach it from another machine")
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print(f"hangar on http://{host}:{port}/v1  models: {', '.join(config.recipe_names())}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
