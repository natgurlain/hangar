"""hangar: serve local models on your own GPUs, one OpenAI-compatible endpoint for all of them.

  hangar ls                         recipes, and which are up
  hangar setup <model>              build its pinned engine, download and verify its files
  hangar up <model> [profile] [--gpu 0,1]
  hangar down <model>|all [--now]   waits for the endpoint's requests to that model to finish (--now: don't)
  hangar status                     bays, GPUs, memory
  hangar log <model>                follow a model's server log
  hangar fit <model> [--vram MiB] [--kv q8_0] [--slots N]
  hangar serve [--port 8081]        the endpoint; swaps models on request
  hangar hold|release <model>       keep a model from being swapped out
  hangar doctor                     check tools, GPUs and recipes
  hangar install-service [--port 8081]   run serve under systemd (survives crashes and reboots)
  hangar uninstall-service
  hangar upgrade                    update hangar (git pull for a checkout, uv tool upgrade for an install)
  hangar --version
"""
import argparse
import json
import os
import time
import urllib.request
import shutil
import subprocess
import sys

from . import __version__, bays, config, fit, gpu, proxy


def cmd_ls(a):
    up = {b["recipe"]: b for b in bays.bays()}
    held = proxy.holds()
    for n in config.recipe_names():
        try:
            r = config.recipe(n)
        except config.ConfigError as e:
            print(f"  {n:<22} BROKEN: {e}")
            continue
        if n in up:
            where = f"gpu {up[n]['gpus']}" if up[n]["gpus"] else "remote"
            state = f"up [{up[n]['profile']}] {where}"
        else:
            state = "parked"
        print(f"  {n:<22} {r.engine:<11} profiles: {', '.join(r.profiles):<26} {state}{'  (held)' if n in held else ''}")


def cmd_setup(a):
    from .setup import setup
    setup(a.model)


def cmd_up(a):
    gpus = [int(x) for x in a.gpu.split(",")] if a.gpu else None
    bays.up(a.model, a.profile, gpus=gpus)


def cmd_down(a):
    names = [b["recipe"] for b in bays.bays()] if a.model == "all" else [a.model]
    for n in names:
        if not a.now:
            _wait_idle(n)
        print(("stopped " if bays.down(n) else "not running: ") + n)


def _wait_idle(name, limit_s=None, poll_s=2.0, sleep=time.sleep):
    """Wait until the endpoint has no request running or queued for `name`, so stopping it cuts nobody off (a client
    gets "this instance is draining" for a request its engine dropped). Returns at once without an endpoint; gives up
    after limit_s (HANGAR_DRAIN_S). A request that arrives right as the engine stops can still fail."""
    limit_s = proxy.DRAIN_S if limit_s is None else limit_s
    t0, said = time.monotonic(), False
    while True:
        st = _serve_status()
        busy = st and (st["inflight"].get(name, 0) + st["queues"].get(name, {}).get("waiting", 0))
        if not busy:
            return True
        if time.monotonic() - t0 >= limit_s:
            print(f"{name}: still busy after {limit_s:.0f} s, stopping it anyway")
            return False
        if not said:
            print(f"{name}: waiting for {busy} request(s) to finish (Ctrl+C, then hangar down {name} --now, to skip)",
                  flush=True)
            said = True
        sleep(poll_s)


def cmd_status(a):
    for g in gpu.gpus():
        on = [b["recipe"] for b in bays.bays() if g.index in b["gpus"]]
        print(f"GPU {g.index} {g.name}: {g.used_mib}/{g.total_mib} MiB used, {g.power_limit_w:.0f} W limit"
              f"  {', '.join(on) or '(empty)'}")
    for b in bays.bays():
        where = "" if b["gpus"] else " (remote)"
        print(f"  {b['recipe']} [{b['profile']}, ctx {b['ctx']}] pid {b['pid']} port {b['port']} "
              f"{b['engine']}@{b['commit'][:8]}{where}")
    if not gpu.gpus():
        print("no NVIDIA GPU found (nvidia-smi)")
    st = _serve_status()
    if st is None:
        print("endpoint: not running (hangar serve, or hangar install-service)")
        return
    print(f"endpoint: port {st['port']}, up {st['uptime_s'] // 60} min{'  DRAINING' if st['draining'] else ''}"
          + (f", held: {', '.join(st['held'])}" if st["held"] else ""))
    for m in sorted(set(st["inflight"]) | set(st["queues"])):
        q = st["queues"].get(m, {})
        wait = f", {q['waiting']} waiting (oldest {q['oldest_wait_s']:.0f} s)" if q.get("waiting") else ""
        print(f"  {m}: {st['inflight'].get(m, 0)} request(s) in progress{wait}")


def _serve_status():
    """The running endpoint's /hangar/status, or None."""
    try:
        port = json.loads((config.HOME / "serve.json").read_text())["port"]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/hangar/status", headers={"Host": "127.0.0.1"})
        with urllib.request.urlopen(req, timeout=3) as r:
            return {**json.loads(r.read()), "port": port}
    except (OSError, ValueError, KeyError):
        return None


def cmd_log(a):
    p = bays.run_dir() / f"{a.model}.log"
    if not p.exists():
        sys.exit(f"no log for {a.model}")
    os.execvp("tail", ["tail", "-n", "60", "-f", str(p)])


def cmd_fit(a):
    r = config.recipe(a.model)
    cards = gpu.gpus()
    vram = a.vram or (cards[0].total_mib if cards else None)
    if not vram:
        sys.exit("no GPU found; pass --vram MiB")
    e = fit.estimate(r, vram, headroom_mib=a.headroom, kv_type=a.kv, slots=a.slots)
    swa = f", {e['swa_layers']} sliding-window ({e['window']} tokens)" if e["swa_layers"] else ""
    print(f"{r.name}: {e['arch']}, {e['layers']} layers ({e['full_attn_layers']} with a full KV cache{swa}), "
          f"{e['kv_heads']} KV heads x {e['k_len']}+{e['v_len']}")
    print(f"  on GPU: weights {e['weights_gpu_mib']} MiB + drafter {e['extra_gpu_mib']} + compute ~{e['compute_mib']} "
          f"+ headroom {e['headroom_mib']}   (kept on CPU: {e['weights_cpu_mib']} MiB)")
    print(f"  KV cache ({e['kv_type']}): {e['kv_bytes_per_token'] / 1024:.1f} KiB per token"
          + (f" + {e['swa_fixed_mib']} MiB fixed for the sliding windows" if e["swa_layers"] else ""))
    print(f"  => about {e['max_ctx']:,} tokens of context fit in {vram} MiB"
          + (f" (model max {e['ctx_max']:,})" if e["ctx_max"] else ""))
    for p in r.profiles.values():
        mark = "ok" if p.ctx <= e["max_ctx"] else "over (needs offload flags or a smaller KV type)"
        extra = "  [profile adds flags: " + " ".join(p.flags) + "]" if p.flags else ""
        print(f"  profile {p.name:<8} {p.ctx:>9,}  {mark}{extra}")
    print("  estimate only: confirm with a real start (hangar up, then hangar log).")


def cmd_serve(a):
    proxy.serve(a.port)


def cmd_install_service(a):
    from . import service
    service.install(a.port)


def cmd_uninstall_service(a):
    from . import service
    service.uninstall()


def cmd_upgrade(a):
    if config.CHECKOUT and (config.ROOT / ".git").exists():
        cmd = ["git", "-C", str(config.ROOT), "pull", "--ff-only"]
    elif shutil.which("uv"):
        cmd = ["uv", "tool", "upgrade", "hangar"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "hangar @ git+https://github.com/natgurlain/hangar"]
    print("$ " + " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(r.returncode)
    print("upgraded. Restart the endpoint to use it: systemctl --user restart hangar (requests in progress finish "
          "first), or stop and start hangar serve. Running models keep running; a recipe change applies when a model "
          "next starts (hangar down <model>).")


def cmd_hold(a):
    proxy.set_hold(a.model, a.cmd == "hold")
    print(("holding " if a.cmd == "hold" else "released ") + a.model)


def cmd_doctor(a):
    ok = True
    for tool, why in (("nvidia-smi", "NVIDIA driver"), ("git", "engine builds"), ("cmake", "engine builds"),
                      ("nvcc", "CUDA toolkit for builds")):
        found = shutil.which(tool)
        print(f"{'ok ' if found else 'MISSING'} {tool:<11} ({why})")
        ok &= bool(found) or tool == "nvcc"
    if err := gpu.problem():
        ok = False
        hint = " (driver updated without a reboot: reboot, or reload the nvidia modules)" if "mismatch" in err else ""
        print(f"BAD nvidia-smi: {err.splitlines()[0]}{hint}")
    for g in gpu.gpus():
        print(f"ok  GPU {g.index}: {g.name}, {g.total_mib} MiB, sm{g.cc.replace('.', '')}, {g.power_limit_w:.0f} W")
    print(f"ok  hangar {__version__}: home {config.HOME}, your recipes and engines in {config.USER}")
    for n in config.recipe_names():
        try:
            config.recipe(n)
            print(f"ok  recipe {n}")
        except config.ConfigError as e:
            ok = False
            print(f"BAD recipe {n}: {e}")
    if shutil.which("nvcc"):
        print(subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
    sys.exit(0 if ok else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="hangar", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"hangar {__version__}")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("ls").set_defaults(f=cmd_ls)
    x = s.add_parser("setup"); x.add_argument("model"); x.set_defaults(f=cmd_setup)
    x = s.add_parser("up"); x.add_argument("model"); x.add_argument("profile", nargs="?"); x.add_argument("--gpu")
    x.set_defaults(f=cmd_up)
    x = s.add_parser("down"); x.add_argument("model"); x.add_argument("--now", action="store_true")
    x.set_defaults(f=cmd_down)
    s.add_parser("status").set_defaults(f=cmd_status)
    x = s.add_parser("log"); x.add_argument("model"); x.set_defaults(f=cmd_log)
    x = s.add_parser("fit"); x.add_argument("model"); x.add_argument("--vram", type=int)
    x.add_argument("--kv", choices=sorted(fit.KV_BYTES)); x.add_argument("--slots", type=int, default=1)
    x.add_argument("--headroom", type=int, default=bays.HEADROOM_MIB); x.set_defaults(f=cmd_fit)
    x = s.add_parser("serve"); x.add_argument("--port", type=int, default=8081); x.set_defaults(f=cmd_serve)
    for c in ("hold", "release"):
        x = s.add_parser(c); x.add_argument("model"); x.set_defaults(f=cmd_hold)
    s.add_parser("doctor").set_defaults(f=cmd_doctor)
    x = s.add_parser("install-service"); x.add_argument("--port", type=int, default=8081)
    x.set_defaults(f=cmd_install_service)
    s.add_parser("uninstall-service").set_defaults(f=cmd_uninstall_service)
    s.add_parser("upgrade").set_defaults(f=cmd_upgrade)
    a = p.parse_args(argv)
    try:
        a.f(a)
    except (config.ConfigError, RuntimeError) as e:
        sys.exit(f"hangar: {e}")


if __name__ == "__main__":
    main()
