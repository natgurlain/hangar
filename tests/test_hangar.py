"""Tests that run anywhere: no GPU, no network. Fake GPUs come from HANGAR_FAKE_GPUS, the engine is fake_engine.py.

  python3 -m unittest discover -s tests -v
"""
import hashlib
import http.client
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hangar import bays, config, fit, gguf, proxy, setup  # noqa: E402

SHA0 = "0" * 64


def write_gguf(path, meta, tensors, align=32):
    """Write a tiny GGUF: meta {key: int|str|list[int]}, tensors {name: n_bytes}."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + s(v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
        else:
            out += struct.pack("<II", 4, v)
    off = 0
    for name, n in tensors.items():
        out += s(name) + struct.pack("<I", 1) + struct.pack("<Q", n) + struct.pack("<I", 0) + struct.pack("<Q", off)
        off += (n + align - 1) // align * align
    out += b"\0" * ((-len(out)) % align)
    for name, n in tensors.items():
        out += b"\1" * n + b"\0" * ((-n) % align)
    Path(path).write_bytes(out)


class Env(unittest.TestCase):
    """Isolated HANGAR_HOME / recipes / engines per test, one fake 24 GB GPU."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hangar-test-"))
        for d in ("home", "recipes", "engines"):
            (self.tmp / d).mkdir()
        self._saved = (config.HOME, config.RECIPES, config.ENGINES, os.environ.get("HANGAR_FAKE_GPUS"))
        config.HOME, config.RECIPES, config.ENGINES = self.tmp / "home", self.tmp / "recipes", self.tmp / "engines"
        os.environ["HANGAR_FAKE_GPUS"] = "24576:0"
        os.environ["HANGAR_FREE_TIMEOUT"] = "2"
        os.environ.pop("FAKE_START_S", None)
        proxy._turns.clear()
        (config.ENGINES / "fake.toml").write_text(
            'name = "fake"\napi_key_env = "FAKE_API_KEY"\n'
            f'command = [{json.dumps(sys.executable)}, {json.dumps(str(ROOT / "tests" / "fake_engine.py"))}]\n'
            'server = ["-m", "{file:model}", "-c", "{ctx}", "--host", "127.0.0.1", "--port", "{port}", "--alias", "{name}"]\n')

    def tearDown(self):
        for b in bays.bays():
            bays.down(b["recipe"], wait_s=5)
        config.HOME, config.RECIPES, config.ENGINES, fake = self._saved
        if fake is None:
            os.environ.pop("HANGAR_FAKE_GPUS", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def recipe(self, name, ctx=4096, extra=""):
        (config.RECIPES / f"{name}.toml").write_text(
            f'name = "{name}"\nengine = "fake"\ncommit = "abcdef1"\nmin_vram_mib = 20000\n'
            f'[files]\nmodel = {{ url = "https://example.invalid/{name}.gguf", sha256 = "{SHA0}" }}\n'
            f'[profiles.default]\nctx = {ctx}\n{extra}')
        r = config.recipe(name)
        p = r.files["model"].local(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return r


class TestConfig(Env):
    def test_real_recipes_parse(self):
        config.RECIPES, config.ENGINES = ROOT / "recipes", ROOT / "engines"
        names = config.recipe_names()
        self.assertIn("qwen4-35b-a3b", names)
        for n in names:
            r = config.recipe(n)
            self.assertIn(r.engine, config.engines())
            self.assertIn("model", r.files)

    def test_rejects_unpinned_and_bad_names(self):
        (config.RECIPES / "x.toml").write_text('name = "x"\nengine = "fake"\ncommit = "main"\n[profiles.a]\nctx = 1\n')
        with self.assertRaises(config.ConfigError):
            config.recipe("x")
        with self.assertRaises(config.ConfigError):
            config.recipe("../etc/passwd")

    def test_expand_refuses_unknown_placeholders(self):
        self.assertEqual(config.expand(["-c", "{ctx}"], {"ctx": 8}), ["-c", "8"])
        for bad in ("{nope}", "{CTX}", "{file:my-draft}"):
            with self.assertRaises(config.ConfigError):
                config.expand([bad], {})

    def test_rejects_loader_env(self):
        self.recipe("a", extra='')
        p = config.RECIPES / "a.toml"
        p.write_text(p.read_text().replace('min_vram_mib', 'env = { LD_PRELOAD = "x.so" }\nmin_vram_mib'))
        with self.assertRaises(config.ConfigError):
            config.recipe("a")


class TestFit(Env):
    def test_hybrid_model_counts_only_full_attention_layers(self):
        r = self.recipe("hyb", extra='[fit]\nfull_attn_every = 4\ncpu_tensors = ["engram"]\nkv_type = "f16"\ncompute_mib = 0\n')
        meta = {"general.architecture": "toy", "toy.block_count": 40, "toy.attention.head_count": 16,
                "toy.attention.head_count_kv": 2, "toy.attention.key_length": 256, "toy.attention.value_length": 256,
                "toy.context_length": 1048576}
        write_gguf(r.files["model"].local("hyb"), meta, {"blk.0.w": 1 << 20, "engram.table": 3 << 20})
        e = fit.estimate(r, vram_mib=100, headroom_mib=0, compute_mib=0)
        self.assertEqual(e["full_attn_layers"], 10)
        self.assertEqual(e["kv_bytes_per_token"], 10 * 2 * 512 * 2)          # 20 KiB per token
        self.assertEqual(e["weights_cpu_mib"], 3)
        self.assertEqual(e["weights_gpu_mib"], 1)
        self.assertEqual(e["max_ctx"], (99 << 20) // (10 * 2 * 512 * 2) // 4096 * 4096)

    def test_per_layer_kv_heads_list(self):
        r = self.recipe("lst", extra='[fit]\nkv_type = "q8_0"\n')
        meta = {"general.architecture": "toy", "toy.block_count": 4, "toy.attention.head_count": 8,
                "toy.attention.head_count_kv": [0, 0, 0, 4], "toy.attention.key_length": 128}
        write_gguf(r.files["model"].local("lst"), meta, {"w": 4096})
        self.assertEqual(fit.model_shape(gguf.read(r.files["model"].local("lst"))[0], {})["full_attn_layers"], 1)

    def test_sliding_window_layers_are_a_fixed_cost(self):
        r = self.recipe("swa", extra='[fit]\nkv_type = "f16"\nubatch = 0\n')
        pat = [True, True, True, True, True, False] * 4                     # Inkling 2: 4 of 24 layers are full
        meta = {"general.architecture": "toy", "toy.block_count": 24, "toy.attention.head_count": 24,
                "toy.attention.head_count_kv": [8] * 24, "toy.attention.key_length": 128,
                "toy.attention.sliding_window": 1024, "toy.attention.sliding_window_pattern": pat}
        write_gguf(r.files["model"].local("swa"), meta, {"w": 4096})
        e = fit.estimate(r, vram_mib=100, headroom_mib=0, compute_mib=0)
        self.assertEqual((e["full_attn_layers"], e["swa_layers"]), (4, 20))
        self.assertEqual(e["kv_bytes_per_token"], 4 * 8 * 256 * 2)            # 16 KiB per token
        self.assertEqual(e["swa_fixed_mib"], 20 * 8 * 256 * 2 * 1024 >> 20)   # 80 MiB for the windows

    def test_split_parts(self):
        p = Path("/m/Q-UD-IQ4_XS-00001-of-00002.gguf")
        self.assertEqual([x.name for x in gguf.split_parts(p)],
                         ["Q-UD-IQ4_XS-00001-of-00002.gguf", "Q-UD-IQ4_XS-00002-of-00002.gguf"])


class TestBaysAndProxy(Env):
    def start_proxy(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy.Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def heartbeat(self, s):
        old = proxy.HEARTBEAT_S
        proxy.HEARTBEAT_S = s
        self.addCleanup(setattr, proxy, "HEARTBEAT_S", old)

    def call(self, port, model, stream=True, host="127.0.0.1", body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        if body is None:
            body = json.dumps({"model": model, "stream": stream, "messages": []})
        c.request("POST", "/v1/chat/completions", body=body,
                  headers={"Content-Type": "application/json", "Host": host, **(headers or {})})
        r = c.getresponse()
        return r.status, r.read().decode()

    def get(self, port, path, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("GET", path, headers=headers or {})
        r = c.getresponse()
        return r.status, r.read().decode()

    def test_up_down(self):
        self.recipe("a")
        b = bays.up("a", log=lambda m: None, wait_s=20)
        self.assertEqual(b["gpus"], [0])
        self.assertEqual(bays.bay("a")["port"], b["port"])
        self.assertTrue(bays.down("a"))
        self.assertIsNone(bays.bay("a"))

    def test_proxy_streams_and_swaps_on_one_gpu(self):
        self.recipe("a")
        self.recipe("b")
        port = self.start_proxy()
        st, txt = self.call(port, "a")
        self.assertEqual(st, 200)
        self.assertIn('"delta": "a"', txt)
        self.assertIn("[DONE]", txt)
        st, txt = self.call(port, "b")                        # one GPU: a must be swapped out
        self.assertEqual(st, 200, txt)
        self.assertIn('"delta": "b"', txt)
        self.assertEqual([b["recipe"] for b in bays.bays()], ["b"])

    def test_a_queued_stream_gets_headers_and_keepalives_before_the_engine_answers(self):
        """Node's fetch drops a request after 5 minutes without response headers: a stream waiting on a busy one-slot
        engine gets its 200 and SSE headers early, comment lines while it waits, then the engine's own events."""
        self.recipe("a")
        self.heartbeat(0.2)
        os.environ["FAKE_QUEUE_S"] = "1"
        self.addCleanup(os.environ.pop, "FAKE_QUEUE_S", None)
        port = self.start_proxy()
        self.call(port, "a", stream=False)                      # up, so the wait below is only the engine's
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        t0 = time.monotonic()
        c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "a", "stream": True, "messages": []}),
                  headers={"Content-Type": "application/json", "Host": "127.0.0.1"})
        r = c.getresponse()
        self.assertLess(time.monotonic() - t0, 0.9, "headers waited for the engine")
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        txt = r.read().decode()
        self.assertIn(": hangar: waiting for the model", txt)
        self.assertIn('"delta": "a"', txt)
        self.assertIn("[DONE]", txt)
        st, txt = self.call(port, "a", stream=False)            # non-streaming requests are passed through as they were
        self.assertEqual(st, 200)
        self.assertNotIn("waiting", txt)

    def test_an_engine_error_after_early_headers_becomes_an_sse_error(self):
        self.recipe("a")
        self.heartbeat(0.2)
        os.environ.update(FAKE_QUEUE_S="0.6", FAKE_POST_STATUS="503")
        self.addCleanup(os.environ.pop, "FAKE_QUEUE_S", None)
        self.addCleanup(os.environ.pop, "FAKE_POST_STATUS", None)
        port = self.start_proxy()
        st, txt = self.call(port, "a")
        self.assertEqual(st, 200)
        self.assertIn('"error"', txt)
        self.assertIn('"code": 503', txt)

    def test_a_serial_engine_gets_one_request_at_a_time_in_arrival_order(self):
        """Strata's own queue is a lock its waiting requests poll: for a serial engine the proxy sends requests on one
        at a time, first come first served, so an agent's request can't lose its turn to newer ones."""
        (config.ENGINES / "fake.toml").write_text((config.ENGINES / "fake.toml").read_text() + "serial = true\n")
        self.recipe("a")
        log = self.tmp / "engine.log"
        os.environ.update(FAKE_QUEUE_S="0.2", FAKE_LOG=str(log))
        self.addCleanup(os.environ.pop, "FAKE_QUEUE_S", None)
        self.addCleanup(os.environ.pop, "FAKE_LOG", None)
        port = self.start_proxy()
        self.call(port, "a", stream=False)                       # up
        log.write_text("")
        out = []

        def send(i):
            st, _ = self.call(port, "a", stream=False,
                              body=json.dumps({"model": "a", "messages": [{"role": "user", "content": f"r{i}"}]}))
            out.append(st)

        ts = []
        for i in range(5):
            ts.append(threading.Thread(target=send, args=(i,)))
            ts[-1].start()
            time.sleep(0.05)                                      # arrive in order, all while r0 is running
        for t in ts:
            t.join()
        self.assertEqual(out, [200] * 5)
        lines = log.read_text().split()
        self.assertEqual(log.read_text().splitlines(),
                         [f"{w} r{i}" for i in range(5) for w in ("start", "end")], lines)

    def test_a_model_on_a_parallel_engine_is_not_queued_by_the_proxy(self):
        self.recipe("a")
        log = self.tmp / "engine.log"
        os.environ.update(FAKE_QUEUE_S="0.3", FAKE_LOG=str(log))
        self.addCleanup(os.environ.pop, "FAKE_QUEUE_S", None)
        self.addCleanup(os.environ.pop, "FAKE_LOG", None)
        port = self.start_proxy()
        self.call(port, "a", stream=False)
        log.write_text("")
        ts = [threading.Thread(target=self.call, args=(port, "a", False)) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(log.read_text().splitlines()[:3], ["start "] * 3)   # all three reached the engine at once

    def test_hold_blocks_swap(self):
        self.recipe("a")
        self.recipe("b")
        port = self.start_proxy()
        self.call(port, "a", stream=False)
        proxy.set_hold("a", True)
        st, txt = self.call(port, "b", stream=False)
        self.assertEqual(st, 503)
        self.assertIn("can't fit b", txt)
        self.assertEqual([b["recipe"] for b in bays.bays()], ["a"])

    def test_two_gpus_run_two_models(self):
        os.environ["HANGAR_FAKE_GPUS"] = "24576:0,24576:0"
        self.recipe("a")
        self.recipe("b")
        port = self.start_proxy()
        self.assertEqual(self.call(port, "a")[0], 200)
        self.assertEqual(self.call(port, "b")[0], 200)
        self.assertEqual(sorted(g for b in bays.bays() for g in b["gpus"]), [0, 1])

    def test_rejects_foreign_host_and_unknown_model(self):
        self.recipe("a")
        port = self.start_proxy()
        self.assertEqual(self.call(port, "a", host="evil.example")[0], 403)
        self.assertEqual(self.call(port, "nope")[0], 404)

    def test_engine_port_needs_the_bay_key(self):
        self.recipe("a")
        b = bays.up("a", log=lambda m: None, wait_s=20)
        self.assertTrue(b["key"])
        self.assertEqual(self.get(b["port"], "/props")[0], 401)
        self.assertEqual(self.get(b["port"], "/props", {"Authorization": f"Bearer {b['key']}"})[0], 200)

    def test_client_keys_in_any_spelling_are_replaced_by_the_bay_key(self):
        self.recipe("a")
        port = self.start_proxy()
        # Node clients send a lowercase header; if it were passed along next to the bay key, the engine would read
        # the client's key first and refuse with 401.
        st, txt = self.call(port, "a", headers={"authorization": "Bearer client-key", "x-api-key": "client-key"})
        self.assertEqual(st, 200, txt)

    def test_requests_during_start_wait_for_it(self):
        os.environ["FAKE_START_S"] = "2"
        self.recipe("a")
        port = self.start_proxy()
        out = []
        ts = [threading.Thread(target=lambda: out.append(self.call(port, "a", stream=False)[0])) for _ in range(3)]
        for i, t in enumerate(ts):
            t.start()
            time.sleep(0.3 * (i > 0))
        for t in ts:
            t.join()
        self.assertEqual(out, [200, 200, 200])

    def test_unfittable_model_evicts_nothing(self):
        self.recipe("a")
        self.recipe("big", extra="")
        (config.RECIPES / "big.toml").write_text(
            (config.RECIPES / "big.toml").read_text().replace("min_vram_mib = 20000", "min_vram_mib = 99999"))
        port = self.start_proxy()
        self.assertEqual(self.call(port, "a", stream=False)[0], 200)
        st, txt = self.call(port, "big", stream=False)
        self.assertEqual(st, 503, txt)
        self.assertEqual([b["recipe"] for b in bays.bays()], ["a"])

    def test_get_is_guarded_and_never_starts_a_model(self):
        self.recipe("a")
        port = self.start_proxy()
        self.assertEqual(self.get(port, "/props?model=a")[0], 409)
        self.assertEqual(bays.bays(), [])
        self.call(port, "a", stream=False)
        self.assertEqual(self.get(port, "/props?model=a")[0], 200)
        self.assertEqual(self.get(port, "/props?model=a", {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.get(port, "/props?model=a", {"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.call(port, "a", headers={"Origin": "https://evil.example"})[0], 403)

    def test_bad_bodies(self):
        self.recipe("a")
        port = self.start_proxy()
        self.assertEqual(self.call(port, "a", body="[1]")[0], 400)
        self.assertEqual(self.call(port, "a", body="nope")[0], 400)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.putrequest("POST", "/v1/chat/completions")
        c.putheader("Content-Length", "-1")
        c.endheaders()
        self.assertEqual(c.getresponse().status, 400)

    def test_busy_gpu_refuses_to_start(self):
        os.environ["HANGAR_FAKE_GPUS"] = "24576:5000"      # something else holds 5 GB
        self.recipe("a")
        with self.assertRaises(RuntimeError) as cm:
            bays.up("a", log=lambda m: None)
        self.assertIn("not free", str(cm.exception))


class TestPrepareAndConfigEngines(Env):
    """Engines configured by a JSON file (Strata), [[prepare]] steps, and recipes sharing a store."""

    COUNT = ("import pathlib, sys; out = pathlib.Path(sys.argv[1]); c = pathlib.Path(sys.argv[2]); "
             "c.write_text(str(int(c.read_text() or 0) + 1) if c.exists() else '1'); out.write_text(sys.argv[3])")

    def write(self, name, top="", tail=""):
        """A recipe with extra top-level keys and trailing tables; its model file exists in its store."""
        (config.RECIPES / f"{name}.toml").write_text(
            f'name = "{name}"\nengine = "fake"\ncommit = "abcdef1"\n{top}'
            f'[files]\nmodel = {{ url = "https://example.invalid/{name}.gguf", sha256 = "{SHA0}" }}\n'
            f'[profiles.default]\nctx = 4096\n{tail}')
        r = config.recipe(name)
        p = r.files["model"].local(r.store)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return r

    def prep_recipe(self, tag="a"):
        counter = self.tmp / "runs"
        r = self.write("prep", 'store = "shared"\n',
                       f'[[prepare]]\nout = "derived/thing.bin"\n'
                       f'cmd = [{json.dumps(sys.executable)}, "-c", {json.dumps(self.COUNT)}, "{{out}}", '
                       f'{json.dumps(str(counter))}, "{tag}"]\n')
        return r, counter

    def test_prepare_runs_once_and_again_when_the_command_changes(self):
        r, counter = self.prep_recipe("a")
        eng = config.engines()["fake"]
        setup.prepare(r, eng, log=lambda *a: None)
        setup.prepare(r, eng, log=lambda *a: None)
        out = r.model_dir() / "derived" / "thing.bin"
        self.assertEqual((counter.read_text(), out.read_text()), ("1", "a"))
        r, _ = self.prep_recipe("b")
        setup.prepare(r, eng, log=lambda *a: None)
        self.assertEqual((counter.read_text(), out.read_text()), ("2", "b"))
        out.unlink()                       # a missing output is made again even with its marker present
        setup.prepare(r, eng, log=lambda *a: None)
        self.assertEqual(counter.read_text(), "3")

    def test_up_refuses_an_unprepared_recipe(self):
        self.prep_recipe()
        with self.assertRaisesRegex(RuntimeError, "not prepared"):
            bays.up("prep", log=lambda *a: None)

    def test_prepare_out_must_stay_in_the_store(self):
        with self.assertRaisesRegex(config.ConfigError, "relative out inside the store"):
            self.write("esc", tail='[[prepare]]\nout = "../elsewhere"\ncmd = ["true"]\n')

    def test_recipes_share_a_store(self):
        a = self.write("one", 'store = "same"\n')
        b = self.write("two", 'store = "same"\n')
        self.assertEqual(a.files["model"].local(a.store).parent, b.files["model"].local(b.store).parent)
        self.assertEqual(a.model_dir().name, "same")

    def test_json_config_engine_gets_flags_in_its_config(self):
        (config.ENGINES / "cfg.toml").write_text(
            'name = "cfg"\ncommand = ["server"]\n'
            'server = ["--config", "{engine_config}", "--port", "{port}"]\n'
            '[config]\nexe = "{src}/bin/engine"\nargs = ["--max-context", "{ctx}", "{args}"]\nmodel_name = "{name}"\n')
        self.write("jc", tail='')
        p = config.RECIPES / "jc.toml"
        s = p.read_text().replace('engine = "fake"', 'engine = "cfg"')
        s = s.replace("[files]", '[serve]\nflags = ["--weights", "{file:model}"]\n'
                                 '[serve.config]\ntokenizer = "{dir}/tok"\n[files]', 1)
        p.write_text(s)
        r = config.recipe("jc")
        eng = config.engines()["cfg"]
        argv = bays.argv(r, r.profile(), eng, 18123)
        self.assertEqual(argv[:2], ["server", "--config"])
        self.assertEqual(argv[3:], ["--port", "18123"])
        cfg = json.loads(Path(argv[2]).read_text())
        self.assertEqual(cfg["args"], ["--max-context", str(r.profile().ctx), "--weights",
                                       str(r.files["model"].local(r.store))])
        self.assertEqual(cfg["model_name"], "jc")
        self.assertEqual(cfg["tokenizer"], str(r.model_dir() / "tok"))
        self.assertTrue(cfg["exe"].endswith("/bin/engine"))
        self.assertEqual(bays.bays(), [])     # the config file is not mistaken for a bay


class RangeServer(SimpleHTTPRequestHandler):
    """Serves DATA with Range support; the first CUT responses stop after HALF the bytes they promised."""
    DATA, CUT, HALF, ranges = b"", 0, 0, []

    def log_message(self, *a):
        pass

    def do_GET(self):
        cls = type(self)
        rng = self.headers.get("Range")
        start, _, end = (rng.split("=")[1] if rng else "0-").partition("-")
        start, end = int(start), (int(end) + 1 if end else len(cls.DATA))
        probe = rng is not None and start == 0 and end == 1      # the size probe is not a download
        if not probe:
            cls.ranges.append(start)
        body = cls.DATA[start:end]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(cls.DATA)}")
        self.end_headers()
        if probe:
            self.wfile.write(body)
            return
        if cls.CUT > 0:
            cls.CUT -= 1
            self.wfile.write(body[: len(body) // 2])
            self.close_connection = True
            return
        self.wfile.write(body)


class TestFetch(Env):
    def serve(self, data, cut=0):
        H = type("H", (RangeServer,), {"DATA": data, "CUT": cut, "ranges": []})
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        setup.time.sleep = lambda s: None          # no retry back-off in tests
        self.addCleanup(lambda: setattr(setup.time, "sleep", time.sleep))
        return f"http://127.0.0.1:{srv.server_address[1]}/m.gguf", H

    def test_download_and_checksum(self):
        data = os.urandom(300_000)
        url, _ = self.serve(data)
        good = config.FileSpec(role="model", sha256=hashlib.sha256(data).hexdigest(), url=url)
        dst = setup.fetch(good, "r", log=lambda m: None)
        self.assertEqual(dst.read_bytes(), data)
        self.assertTrue(dst.with_name(dst.name + ".ok").exists())
        with self.assertRaises(SystemExit):
            setup.fetch(config.FileSpec(role="model", sha256=SHA0, url=url), "r2", log=lambda m: None)

    def test_resume_from_partial_file(self):
        data = os.urandom(300_000)
        url, H = self.serve(data)
        spec = config.FileSpec(role="model", sha256=hashlib.sha256(data).hexdigest(), url=url)
        part = spec.local("r").with_name(spec.local("r").name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data[:100_000])
        self.assertEqual(setup.fetch(spec, "r", log=lambda m: None).read_bytes(), data)
        self.assertEqual(H.ranges, [100_000])

    def test_parallel_download_with_cuts_resumes_every_range(self):
        data = os.urandom(1_000_000)
        url, H = self.serve(data, cut=3)
        self.addCleanup(setattr, setup, "MIN_PARALLEL", setup.MIN_PARALLEL)
        setup.MIN_PARALLEL = 1
        spec = config.FileSpec(role="model", sha256=hashlib.sha256(data).hexdigest(), url=url)
        part = spec.local("r").with_name(spec.local("r").name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data[:100_000])                  # a one-connection download got this far
        self.assertEqual(setup.fetch(spec, "r", log=lambda m: None).read_bytes(), data)
        self.assertGreaterEqual(len(H.ranges), setup.CONNS)
        self.assertTrue(all(r >= 100_000 for r in H.ranges))   # the prefix was kept
        self.assertFalse(part.with_name(part.name + ".ranges").exists())

    def test_connection_cut_resumes_instead_of_deleting(self):
        data = os.urandom(400_000)
        url, H = self.serve(data, cut=2)
        spec = config.FileSpec(role="model", sha256=hashlib.sha256(data).hexdigest(), url=url)
        self.assertEqual(setup.fetch(spec, "r", log=lambda m: None).read_bytes(), data)
        self.assertEqual(H.ranges, [0, 200_000, 300_000])


if __name__ == "__main__":
    unittest.main()
