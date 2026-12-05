"""A stand-in for llama-server in tests: /health, /props, and a streaming /v1/chat/completions."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
PORT = int(args[args.index("--port") + 1])
NAME = args[args.index("--alias") + 1]
CTX = int(args[args.index("-c") + 1])
KEY = os.environ.get("FAKE_API_KEY")
time.sleep(float(os.environ.get("FAKE_START_S", 0.3)))  # start-up time, like a real server loading weights
if os.environ.get("FAKE_CHILD"):                         # a helper process, like Strata's engine under its server
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.environ["FAKE_CHILD"], "w") as f:
        f.write(str(child.pid))
USAGE = {"prompt_tokens": 120, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 100}}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, obj, ctype="application/json"):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _authed(self):
        if KEY and self.headers.get("Authorization") != f"Bearer {KEY}":
            self.send_error(401)
            return False
        return True

    def do_GET(self):
        if self.path.startswith("/health"):          # public, like llama-server
            if os.environ.get("FAKE_HEALTH_FILE") and os.path.exists(os.environ["FAKE_HEALTH_FILE"]):
                self.send_error(500, "unhealthy")
                return
            return self._send({"status": "ok"})
        if not self._authed():
            return
        if self.path.startswith("/props"):
            return self._send({"n_ctx": CTX, "model": NAME})
        self.send_error(404)

    def do_POST(self):
        if not self._authed():
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        tag = (body.get("messages") or [{}])[0].get("content", "")
        log = os.environ.get("FAKE_LOG")
        if log:                                                     # what reached the engine, and when it finished
            with open(log, "a") as f:
                f.write(f"start {tag}\n")
        time.sleep(float(os.environ.get("FAKE_QUEUE_S", 0)))       # waiting behind other requests, like a one-slot engine
        if log:
            with open(log, "a") as f:
                f.write(f"end {tag}\n")
        if os.environ.get("FAKE_POST_STATUS"):
            self.send_error(int(os.environ["FAKE_POST_STATUS"]), "engine says no")
            return
        if not body.get("stream"):
            return self._send({"model": NAME, "choices": [{"message": {"content": f"hi from {NAME}"}}], "usage": USAGE})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for word in ("hi", "from", NAME):
            self.wfile.write(f"data: {json.dumps({'model': NAME, 'delta': word})}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(f"data: {json.dumps({'model': NAME, 'choices': [], 'usage': USAGE})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
