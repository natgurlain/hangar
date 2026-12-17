"""Tests that run anywhere: no GPU, no network. Fake GPUs come from HANGAR_FAKE_GPUS, the engine is fake_engine.py.

  python3 -m unittest discover -s tests -v
"""
import hashlib
import http.client
import json
import signal
import subprocess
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
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hangar import bays, config, fit, gguf, obs, proxy, service, setup  # noqa: E402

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
        self._saved_user = config.USER
        config.HOME, config.RECIPES, config.ENGINES = self.tmp / "home", self.tmp / "recipes", self.tmp / "engines"
        config.USER = self.tmp / "user"
        self.addCleanup(setattr, config, "USER", self._saved_user)
        os.environ["HANGAR_FAKE_GPUS"] = "24576:0"
        os.environ["HANGAR_FREE_TIMEOUT"] = "2"
        os.environ.pop("FAKE_START_S", None)
        proxy._turns.clear()
        proxy._last_used.clear()
        self._residency = proxy.MIN_RESIDENCY_S
        proxy.MIN_RESIDENCY_S = 0          # swap tests swap at once; swap protection has its own test
        self.addCleanup(setattr, proxy, "MIN_RESIDENCY_S", self._residency)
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
            if r.gpus > 0:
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

    def test_allowed_hosts(self):
        port = self.start_proxy()
        self.assertEqual(self.get(port, "/v1/models", headers={"Host": "gpubox:18081"})[0], 403)
        with mock.patch.object(proxy, "ALLOWED", proxy._hosts(" GPUbox , box.example.ts.net,")):
            for host, code in (("gpubox:18081", 200), ("GpuBox", 200), ("box.example.ts.net:18081", 200),
                               ("127.0.0.1", 200), ("evil.example", 403), ("gpubox.evil.example", 403)):
                self.assertEqual(self.get(port, "/v1/models", headers={"Host": host})[0], code, host)
            self.assertEqual(self.get(port, "/v1/models", headers={"Host": "gpubox", "Origin": "https://evil.example"})[0], 403)
        self.assertEqual(proxy._hosts(""), frozenset(proxy.LOCAL))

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

    def test_engine_patches_are_applied_and_rebuilt_when_they_change(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            repo, patch = d / "repo", d / "fix.patch"
            repo.mkdir()
            git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
            (repo / "a.txt").write_text("old\n")
            for c in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
                subprocess.run(git + c, check=True)
            sha = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
            fix = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-old\n+%s\n"
            eng = config.Engine(name="e", repo=str(repo), binary="a.txt", steps=[], server=[], patches={sha: [patch]})
            src, logs = d / "src", []
            with mock.patch.object(config.Engine, "src", lambda self, commit: src), \
                    mock.patch.object(setup.gpu, "cuda_arch", lambda: "86"), \
                    mock.patch.object(setup.shutil, "which", lambda t: t):
                for want in ("new", "newer"):
                    patch.write_text(fix % want)
                    setup.build_engine(eng, sha, logs.append)
                    self.assertEqual((src / "a.txt").read_text(), want + "\n")
                logs.clear()
                setup.build_engine(eng, sha, logs.append)
                self.assertTrue(logs[0].startswith("ok"), logs)
                eng.patches = {}
                setup.build_engine(eng, sha, logs.append)
                self.assertEqual((src / "a.txt").read_text(), "old\n")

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
        real_sleep = setup.time.sleep              # setup.time is the time module: keep the real one to put back
        setup.time.sleep = lambda s: None          # no retry back-off in tests
        self.addCleanup(setattr, setup.time, "sleep", real_sleep)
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


class TestProduction(Env):
    start_proxy, call, get = TestBaysAndProxy.start_proxy, TestBaysAndProxy.call, TestBaysAndProxy.get

    def env(self, **kw):
        for k, v in kw.items():
            os.environ[k] = str(v)
            self.addCleanup(os.environ.pop, k, None)

    def test_down_waits_for_requests_in_progress(self):
        from hangar import __main__ as cli
        busy = {"inflight": {"a": 1}, "queues": {"a": {"waiting": 1}}}
        idle = {"inflight": {}, "queues": {"a": {"waiting": 0}}}
        seen = iter([busy, busy, idle])
        slept = []
        real = cli._serve_status
        cli._serve_status = lambda: next(seen)
        self.addCleanup(setattr, cli, "_serve_status", real)
        self.assertTrue(cli._wait_idle("a", limit_s=60, sleep=slept.append))
        self.assertEqual(len(slept), 2)                        # polled until a had nothing running or queued
        cli._serve_status = lambda: busy
        self.assertFalse(cli._wait_idle("a", limit_s=0, sleep=slept.append))   # gives up at the limit
        cli._serve_status = lambda: None
        self.assertTrue(cli._wait_idle("a", limit_s=60, sleep=slept.append))   # no endpoint: nothing to wait for

    def test_a_model_in_use_is_not_swapped_out(self):
        self.recipe("a")
        self.recipe("b")
        proxy.MIN_RESIDENCY_S = 60
        port = self.start_proxy()
        self.assertEqual(self.call(port, "a", stream=False)[0], 200)
        st, txt = self.call(port, "b", stream=False)             # one GPU, and a was used just now
        self.assertEqual(st, 503)
        self.assertIn("a is in use", txt)
        self.assertEqual([b["recipe"] for b in bays.bays()], ["a"])
        proxy._last_used["a"] = time.time() - 61                 # idle long enough: b may take the card
        self.assertEqual(self.call(port, "b", stream=False)[0], 200)
        self.assertEqual([b["recipe"] for b in bays.bays()], ["b"])

    def test_each_request_is_logged_with_timings_and_tokens(self):
        self.recipe("a")
        port = self.start_proxy()
        self.call(port, "a")
        self.call(port, "a", stream=False)
        lines = [json.loads(x) for x in (config.HOME / "requests.jsonl").read_text().splitlines()]
        self.assertEqual([(x["model"], x["stream"], x["status"]) for x in lines], [("a", True, 200), ("a", False, 200)])
        for x in lines:
            self.assertEqual(x["usage"], {"prompt": 120, "completion": 3, "cached": 100})
            self.assertGreater(x["bytes"], 0)
            self.assertGreaterEqual(x["duration_s"], x["ttfb_s"])
        self.assertNotIn("messages", json.dumps(lines))         # nothing of the request's content is kept

    def test_metrics_and_status(self):
        (config.ENGINES / "fake.toml").write_text((config.ENGINES / "fake.toml").read_text() + "serial = true\n")
        self.recipe("a")
        self.env(FAKE_QUEUE_S=1.5)
        port = self.start_proxy()
        self.call(port, "a", stream=False)
        ts = [threading.Thread(target=self.call, args=(port, "a", False)) for _ in range(3)]
        try:
            for t in ts:
                t.start()
            for _ in range(40):                                 # until all three have arrived
                st = json.loads(self.get(port, "/hangar/status")[1])
                if st["inflight"].get("a") == 3:
                    break
                time.sleep(0.05)
            time.sleep(0.2)
            st = json.loads(self.get(port, "/hangar/status")[1])
            self.assertEqual(st["up"], ["a"])
            self.assertEqual(st["inflight"], {"a": 3})
            self.assertEqual(st["queues"]["a"]["waiting"], 2)   # one at the engine, two waiting their turn
            self.assertGreaterEqual(st["queues"]["a"]["oldest_wait_s"], 0.1)
        finally:
            for t in ts:                                        # never leave a request behind to start an engine
                t.join()
        code, text = self.get(port, "/metrics")
        self.assertEqual(code, 200)
        self.assertIn('hangar_requests_total{model="a",status="200"}', text)
        self.assertIn('hangar_tokens_total{model="a",kind="cached"}', text)
        self.assertIn('hangar_model_up{model="a"} 1', text)
        self.assertIn('hangar_queue_waiting{model="a"} 0', text)
        self.assertEqual(self.get(port, "/metrics", headers={"Host": "evil.example"})[0], 403)

    def test_watchdog_cleans_up_an_engine_that_died_and_what_it_left_running(self):
        self.recipe("a")
        child_file = self.tmp / "child.pid"
        self.env(FAKE_CHILD=child_file)
        b = bays.up("a", log=lambda m: None, wait_s=20)
        child = int(child_file.read_text())
        os.kill(b["pid"], signal.SIGKILL)                        # the server dies; its child keeps running
        time.sleep(0.3)
        logs = []
        proxy.watchdog_round({}, log=logs.append)
        self.assertIn("a exited", " ".join(logs))
        self.assertEqual(bays.states(), [])
        time.sleep(0.3)
        with self.assertRaises(ProcessLookupError):
            for _ in range(20):                                  # killed: gone once its parent reaped it
                os.kill(child, 0)
                if bays._proc_stat(child) and bays._proc_stat(child)[0] == "Z":
                    raise ProcessLookupError
                time.sleep(0.1)

    def test_watchdog_stops_an_engine_whose_health_check_keeps_failing(self):
        self.recipe("a")
        flag = self.tmp / "unhealthy"
        self.env(FAKE_HEALTH_FILE=flag)
        bays.up("a", log=lambda m: None, wait_s=20)
        fails, logs = {}, []
        proxy.watchdog_round(fails, log=logs.append)
        self.assertEqual(fails, {})                             # healthy
        flag.write_text("x")
        for _ in range(proxy.HEALTH_FAILS - 1):
            proxy.watchdog_round(fails, log=logs.append)
        self.assertIsNotNone(bays.bay("a"))                     # not yet: one bad check is not enough
        proxy.watchdog_round(fails, log=logs.append)
        self.assertIsNone(bays.bay("a"))
        self.assertIn("failed 3 health checks", " ".join(logs))

    def test_sigterm_lets_requests_in_progress_finish(self):
        """A graceful restart: the request in flight gets its whole answer, the process then exits by itself."""
        self.recipe("a")
        self.env(FAKE_QUEUE_S=2)
        env = {**os.environ, "HANGAR_HOME": str(config.HOME), "HANGAR_RECIPES": str(config.RECIPES),
               "HANGAR_ENGINES": str(config.ENGINES), "HANGAR_CONFIG": str(config.USER), "PYTHONPATH": str(ROOT)}
        srv = subprocess.Popen([sys.executable, "-m", "hangar", "serve", "--port", "0"], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(srv.kill)
        for _ in range(400):
            if (config.HOME / "serve.json").exists() or srv.poll() is not None:
                break
            time.sleep(0.05)
        self.assertIsNone(srv.poll(), srv.stdout.read() if srv.poll() is not None else "")
        port = json.loads((config.HOME / "serve.json").read_text())["port"]
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.call(port, "a")))
        t.start()
        for _ in range(200):                                     # wait until the request is at the engine
            if bays.bay("a") and bays.bay("a").get("ready"):
                break
            time.sleep(0.05)
        time.sleep(0.5)
        srv.send_signal(signal.SIGTERM)
        t.join(30)
        self.assertEqual(out["r"][0], 200)
        self.assertIn("[DONE]", out["r"][1])
        self.assertEqual(srv.wait(30), 0)
        self.assertIn("stopped", srv.stdout.read())

    def test_service_units(self):
        u = service.units(18081, python="/usr/bin/python3", env={"HANGAR_HOME": "/srv/h", "PATH": "/usr/bin"})
        sock, svc = u["hangar.socket"], u["hangar.service"]
        self.assertIn("ListenStream=127.0.0.1:18081", sock)
        self.assertIn("ExecStart=/usr/bin/python3 -m hangar serve --port 18081", svc)
        self.assertIn('Environment=HANGAR_HOME="/srv/h"', svc)
        self.assertIn("KillMode=process", svc)                 # a restart must not stop the models
        self.assertIn("Restart=always", svc)
        self.assertIn(f"TimeoutStopSec={int(proxy.DRAIN_S) + 60}", svc)
        self.assertIn(f'Environment=PYTHONPATH="{config.ROOT}"', svc)

    def _serve_on(self, fd, env):
        """hangar serve on an inherited socket, the way systemd starts it (fd 3, LISTEN_PID = its own pid)."""
        boot = ("import os,sys; os.dup2(int(sys.argv[1]), 3); os.environ['LISTEN_FDS']='1'; "
                "os.environ['LISTEN_PID']=str(os.getpid()); "
                "os.execv(sys.executable, [sys.executable, '-m', 'hangar', 'serve', '--port', '0'])")
        p = subprocess.Popen([sys.executable, "-c", boot, str(fd)], env=env, pass_fds=(fd,),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(p.kill)
        return p

    def test_a_restart_under_socket_activation_drops_nothing(self):
        """The old process finishes its request; a client that connects while it drains waits in the socket and is
        answered by the next process."""
        self.recipe("a")
        self.env(FAKE_QUEUE_S=2)
        env = {**os.environ, "HANGAR_HOME": str(config.HOME), "HANGAR_RECIPES": str(config.RECIPES),
               "HANGAR_ENGINES": str(config.ENGINES), "HANGAR_CONFIG": str(config.USER), "PYTHONPATH": str(ROOT)}
        import socket as socketlib
        ls = socketlib.create_server(("127.0.0.1", 0), backlog=64)
        port = ls.getsockname()[1]
        self.addCleanup(ls.close)
        a = self._serve_on(ls.fileno(), env)
        self.assertEqual(self.call(port, "a", stream=False)[0], 200)   # up; the model stays up across the restart
        out = {}
        t1 = threading.Thread(target=lambda: out.update(first=self.call(port, "a")))
        t1.start()
        time.sleep(0.5)
        a.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        t2 = threading.Thread(target=lambda: out.update(second=self.call(port, "a", stream=False)))
        t2.start()                                             # arrives while the old process drains
        self.assertEqual(a.wait(30), 0)
        self.assertIn("draining", a.stdout.read())
        b = self._serve_on(ls.fileno(), env)
        t1.join(30)
        t2.join(30)
        self.assertEqual(out["first"][0], 200)
        self.assertIn("[DONE]", out["first"][1])
        self.assertEqual(out["second"][0], 200)
        self.assertIn("hi from a", out["second"][1])
        b.send_signal(signal.SIGTERM)
        self.assertEqual(b.wait(30), 0)

    def test_your_recipes_and_engines_add_to_and_replace_bundled_ones(self):
        self.recipe("a")
        (config.USER / "recipes").mkdir(parents=True)
        (config.USER / "engines").mkdir(parents=True)
        (config.USER / "recipes" / "mine.toml").write_text((config.RECIPES / "a.toml").read_text().replace('"a"', '"mine"'))
        (config.USER / "recipes" / "a.toml").write_text((config.RECIPES / "a.toml").read_text().replace("4096", "8192"))
        (config.USER / "engines" / "fake.toml").write_text((config.ENGINES / "fake.toml").read_text() + "serial = true\n")
        self.assertEqual(config.recipe_names(), ["a", "mine"])
        self.assertEqual(config.recipe("a").profile().ctx, 8192)           # yours replaces the bundled one
        self.assertTrue(config.engines()["fake"].serial)

    def test_package_build_ships_recipes_engines_and_tools(self):
        """What `uv tool install` gets: the wheel has the CLI entry point and the data the recipes need."""
        if not shutil.which("uv"):
            self.skipTest("uv not installed")
        out = self.tmp / "dist"
        r = subprocess.run(["uv", "build", "--wheel", "-o", str(out), str(ROOT)], capture_output=True, text=True)
        if r.returncode and "network" in (r.stderr + r.stdout).lower():
            self.skipTest("no network for the build backend")
        self.assertEqual(r.returncode, 0, r.stderr)
        import zipfile
        names = zipfile.ZipFile(next(out.glob("*.whl"))).namelist()
        self.assertIn("hangar/_data/recipes/qwen4-35b-a3b.toml", names)
        for want in ("hangar/_data/recipes/qwen4-35b-a3b.toml", "hangar/_data/engines/strata.toml",
                     "hangar/_data/tools/strata_expert_profile.py", "hangar/proxy.py"):
            self.assertIn(want, names)
        self.assertTrue(any(n.endswith("entry_points.txt") for n in names))


class TestRemoteAndIdle(Env):
    """Remote (gpus = 0) bays, auto_start = false, and watchdog idle/max_uptime auto-shutdown."""

    start_proxy, call, get = TestBaysAndProxy.start_proxy, TestBaysAndProxy.call, TestBaysAndProxy.get

    def _remote_recipe(self, name, extra=""):
        (config.RECIPES / f"{name}.toml").write_text(
            f'name = "{name}"\nengine = "fake"\ncommit = "deadbeef"\ngpus = 0\n{extra}\n'
            f'[files]\nmodel = {{ url = "https://example.invalid/{name}.gguf", sha256 = "{SHA0}" }}\n'
            f'[profiles.default]\nctx = 4096\n'
        )
        r = config.recipe(name)
        p = r.files["model"].local(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return r

    def test_remote_bay_runs_alongside_local_gpu_without_eviction(self):
        self.recipe("local")
        self._remote_recipe("cloud")
        port = self.start_proxy()
        self.assertEqual(self.call(port, "local", stream=False)[0], 200)
        self.assertEqual(self.call(port, "cloud", stream=False)[0], 200)
        up = {b["recipe"]: b for b in bays.bays()}
        self.assertEqual(set(up), {"local", "cloud"})
        self.assertEqual(up["local"]["gpus"], [0])
        self.assertEqual(up["cloud"]["gpus"], [])

    def test_auto_start_false_requires_manual_up(self):
        self._remote_recipe("cloud", extra="auto_start = false\n")
        port = self.start_proxy()
        st, body = self.call(port, "cloud", stream=False)
        self.assertEqual(st, 503)
        self.assertIn("manual start required", body)
        self.assertIsNone(bays.bay("cloud"))
        bays.up("cloud", log=lambda *_: None)
        st, body = self.call(port, "cloud", stream=False)
        self.assertEqual(st, 200)
        self.assertIn("hi from cloud", body)

    def test_watchdog_stops_idle_and_respects_hold(self):
        self._remote_recipe("cloud", extra="idle_timeout_s = 10\n")
        b = bays.up("cloud", log=lambda *_: None)
        proxy._last_used["cloud"] = time.time() - 30
        proxy.set_hold("cloud", True)
        proxy.watchdog_round({}, log=lambda *_: None)
        self.assertIsNotNone(bays.bay("cloud"))          # held: stays up
        proxy.set_hold("cloud", False)
        proxy.watchdog_round({}, log=lambda *_: None)
        self.assertIsNone(bays.bay("cloud"))             # unheld + idle: stopped
        self.assertFalse(bays.is_alive(b))

    def test_watchdog_stops_on_max_uptime(self):
        self._remote_recipe("cloud", extra="max_uptime_s = 10\n")
        b = bays.up("cloud", log=lambda *_: None)
        b["started"] = time.time() - 30
        bays._save(b)
        proxy._last_used["cloud"] = time.time()          # recently used, but past max_uptime_s
        proxy.watchdog_round({}, log=lambda *_: None)
        self.assertIsNone(bays.bay("cloud"))

    def test_http_control_up_down_hold_and_rich_status(self):
        self._remote_recipe("cloud", extra="auto_start = false\nidle_timeout_s = 1800\n")
        port = self.start_proxy()

        def post(path, payload):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                return r.status, json.loads(r.read())
            finally:
                conn.close()

        st = json.loads(self.get(port, "/hangar/status")[1])
        self.assertEqual(st["models"]["cloud"]["state"], "parked")
        self.assertEqual(st["models"]["cloud"]["location"], "remote")
        self.assertEqual(st["models"]["cloud"]["idle_timeout_s"], 1800)

        code, body = post("/hangar/up", {"model": "cloud"})
        self.assertEqual(code, 202)
        self.assertEqual(body["state"], "starting")

        deadline = time.time() + 10
        while time.time() < deadline:
            st = json.loads(self.get(port, "/hangar/status")[1])
            if st["models"]["cloud"]["state"] == "up":
                break
            time.sleep(0.1)
        self.assertEqual(st["models"]["cloud"]["state"], "up")

        code, body = post("/hangar/hold", {"model": "cloud"})
        self.assertEqual(code, 200)
        self.assertTrue(body["held"])
        st = json.loads(self.get(port, "/hangar/status")[1])
        self.assertTrue(st["models"]["cloud"]["held"])

        code, body = post("/hangar/release", {"model": "cloud"})
        self.assertEqual(code, 200)
        self.assertFalse(body["held"])

        code, body = post("/hangar/down", {"model": "cloud"})
        self.assertEqual(code, 202)
        self.assertEqual(body["state"], "stopping")

        deadline = time.time() + 10
        while time.time() < deadline:
            st = json.loads(self.get(port, "/hangar/status")[1])
            if st["models"]["cloud"]["state"] == "parked":
                break
            time.sleep(0.1)
        self.assertEqual(st["models"]["cloud"]["state"], "parked")

    def test_bundled_colab_recipes_validate(self):
        config.RECIPES = ROOT / "recipes"
        config.ENGINES = ROOT / "engines"
        eng = config.engines()["colab-g4"]
        for name in ("qwen4-35b-a3b-colab",):
            r = config.recipe(name)
            self.assertEqual(r.gpus, 0)
            self.assertFalse(r.auto_start)
            self.assertGreater(r.idle_timeout_s, 0)
            self.assertGreater(r.max_uptime_s, 0)
            cmd = bays.argv(r, r.profile(), eng, 18123)
            self.assertIn("--port", cmd)
            self.assertIn("18123", cmd)



    def test_prefer_when_up_routes_to_remote_and_falls_back(self):
        self.recipe("local")
        lp = config.RECIPES / "local.toml"
        lp.write_text(lp.read_text().replace('min_vram_mib = 20000\n', 'min_vram_mib = 20000\nprefer_when_up = "cloud"\n', 1))
        self._remote_recipe("cloud", extra="auto_start = false\n")
        bays.up("local")
        obj = {"model": "local", "messages": [{"role": "user", "content": "hi"}]}
        body = json.dumps(obj).encode()

        # While cloud is parked, requests stay on local.
        target, fwd = proxy._resolve_target("local", obj, body)
        self.assertEqual(target, "local")
        self.assertEqual(json.loads(fwd)["model"], "local")

        # Once cloud is up, requests route to cloud with rewritten model name.
        bays.up("cloud")
        target, fwd = proxy._resolve_target("local", obj, body)
        self.assertEqual(target, "cloud")
        self.assertEqual(json.loads(fwd)["model"], "cloud")

        # While cloud is stopping, traffic immediately falls back to local.
        with proxy._inflight_lock:
            proxy._stopping.add("cloud")
        try:
            target, fwd = proxy._resolve_target("local", obj, body)
            self.assertEqual(target, "local")
            self.assertEqual(json.loads(fwd)["model"], "local")
        finally:
            with proxy._inflight_lock:
                proxy._stopping.discard("cloud")

        bays.down("cloud")
        target, fwd = proxy._resolve_target("local", obj, body)
        self.assertEqual(target, "local")
        bays.down("local")

    def test_colab_quota_parser_and_ledger(self):
        from hangar import quota
        sample = "Current balance: 2500.00 compute units\nUsage rate: 10.05/hr\nActive assignments: 1\n"
        self.assertEqual(quota.parse_usage(sample), (2500.0, 10.05, 1))
        first = quota._update_ledger(2500.0, 10.05, 1, now=1_700_000_000)
        self.assertEqual(first["balance_cu"], 2500.0)
        self.assertEqual(first["used_today_cu"], 0.0)
        self.assertEqual(first["used_session_cu"], 0.0)
        self.assertEqual(first["est_hours_left"], 248.8)

        second = quota._update_ledger(2495.5, 10.05, 1, now=1_700_001_800)
        self.assertEqual(second["used_today_cu"], 4.5)
        self.assertEqual(second["used_session_cu"], 4.5)

        after_stop = quota._update_ledger(2495.0, 0.0, 0, now=1_700_002_000)
        self.assertEqual(after_stop["used_today_cu"], 5.0)
        self.assertEqual(after_stop["used_session_cu"], 0.0)
        self.assertIsNone(after_stop["est_hours_left"])

    def test_watchdog_reaps_stuck_starting_bay(self):
        self._remote_recipe("stuck", extra="auto_start = false\nstart_timeout_s = 10\n")
        bays.up("stuck")
        st = bays.bay("stuck")
        st["ready"] = False
        st["started"] = time.time() - 30
        bays._save(st)

        proxy.watchdog_round({}, log=lambda *_: None)
        self.assertIsNone(bays.bay("stuck"))
        self.assertIn("did not become ready within 10s", proxy._start_errors.get("stuck", ""))

    def test_models_endpoint_exposes_context_capabilities_and_defaults(self):
        self.recipe("a", ctx=65536, extra=(
            '\n[meta]\nmax_completion_tokens = 32768\ncapabilities = ["tools", "reasoning"]\n'
            '\n[defaults]\ntemperature = 1.0\ntop_p = 0.95\n'
            '\n[defaults.modes.non_thinking]\ntemperature = 0.7\npresence_penalty = 1.5\n'
        ))
        port = self.start_proxy()
        code, body = self.get(port, "/v1/models")
        self.assertEqual(code, 200)
        m = {x["id"]: x for x in json.loads(body)["data"]}["a"]
        self.assertEqual(m["context_length"], 65536)
        self.assertEqual(m["max_model_len"], 65536)
        self.assertEqual(m["max_completion_tokens"], 32768)
        self.assertEqual(m["capabilities"], ["tools", "reasoning"])
        self.assertEqual(m["default_parameters"], {"temperature": 1.0, "top_p": 0.95})
        self.assertEqual(m["mode_parameters"], {"non_thinking": {"temperature": 0.7, "presence_penalty": 1.5}})

        code, single = self.get(port, "/v1/models/a")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(single), m)
        self.assertEqual(self.get(port, "/v1/models/nope")[0], 404)
