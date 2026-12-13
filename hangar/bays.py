"""Bays: one running model server each, pinned to its own GPU(s) with CUDA_VISIBLE_DEVICES.

State lives in $HANGAR_HOME/run/<recipe>.json. Engines run in their own process group (setsid), so `down`
stops the server and anything it spawned. Ports are internal (127.0.0.1:18100+) and, for engines that support it,
guarded by a random per-bay API key that only the proxy knows; clients use the proxy.
"""
import json
import os
import secrets
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from . import config, gpu

BASE_PORT = int(os.environ.get("HANGAR_BASE_PORT", 18100))
HEADROOM_MIB = int(os.environ.get("HANGAR_HEADROOM_MIB", 768))   # left free for a desktop / driver


def run_dir():
    d = config.HOME / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _proc_stat(pid):
    """(state letter, start time) of a process, or None if unknown on this platform."""
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
        rest = s[s.rindex(")") + 2:].split()
        return rest[0], rest[19]
    except (OSError, ValueError, IndexError):
        pass
    try:
        out = subprocess.run(["ps", "-o", "stat=,lstart=", "-p", str(pid)], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        return (out[0], out[1:].strip()) if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _alive(pid, started_as=None):
    """Is `pid` running (not a zombie) and, if we know its start time, still the same process?"""
    try:  # reap first: a server we started that has exited is a zombie and would still answer kill(0)
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    st = _proc_stat(pid)
    if st and st[0] == "Z":       # exited child of another process (e.g. the proxy), not yet reaped
        return False
    if started_as and st and st[1] != started_as:
        return False              # pid was reused after a reboot or crash
    return True


def states():
    """Every bay state file as it is, dead or alive (the watchdog decides what to do with each)."""
    out = []
    for p in run_dir().glob("*.json"):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
    return out


def is_alive(b):
    return _alive(b["pid"], b.get("proc_start"))


def reap(b):
    """Clean up a bay whose server exited: kill what is left of its process group (an engine child can outlive the
    server and keep the GPU busy), unless the pid now belongs to another process, then remove its state."""
    pid = b["pid"]
    try:
        os.kill(pid, 0)
        reused = (st := _proc_stat(pid)) is not None and st[0] != "Z" and b.get("proc_start") not in (None, st[1])
    except ProcessLookupError:
        reused = False
    except PermissionError:
        reused = True
    if not reused:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    (run_dir() / f"{b['recipe']}.json").unlink(missing_ok=True)


def healthy(b, timeout_s=10):
    eng = config.engines().get(b["engine"])
    url = f"http://127.0.0.1:{b['port']}{eng.health if eng else '/health'}"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.status == 200
    except OSError:
        return False


def bays():
    """Running bays, newest first. Stale state files (process gone) are removed."""
    out = []
    for p in run_dir().glob("*.json"):
        try:
            b = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if not _alive(b["pid"], b.get("proc_start")):
            reap(b)               # also ends anything the dead server left running on the GPU
            continue
        out.append(b)
    return sorted(out, key=lambda b: -b["started"])


def bay(name):
    return next((b for b in bays() if b["recipe"] == name), None)


def _free_port():
    used = {b["port"] for b in bays()}
    for port in range(BASE_PORT, BASE_PORT + 100):
        if port in used:
            continue
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port")


def pick_gpus(recipe, free=()):
    """GPUs for `recipe`, pretending the bays on GPUs in `free` were stopped. None if it can't fit."""
    if recipe.gpus == 0:
        return []
    taken = {i for b in bays() for i in b["gpus"]} - set(free)
    cards = [g for g in gpu.gpus() if g.index not in taken and g.total_mib >= recipe.min_vram_mib]
    cards.sort(key=lambda g: (-g.free_mib, g.index))
    return [g.index for g in cards[: recipe.gpus]] if len(cards) >= recipe.gpus else None


def argv(recipe, profile, eng, port):
    values = config.values(recipe, eng, ctx=profile.ctx, port=port)
    if eng.command:
        base = config.expand(eng.command, values)
    else:
        base = [str(eng.src(recipe.commit) / eng.binary)]
    flags = config.expand(recipe.flags + profile.flags, values)
    if not eng.config:
        return base + config.expand(eng.server, values) + flags
    # The server reads a JSON config: the flags go into it, and its path into the command line.
    cfg = config.expand_json(config.merge(eng.config, recipe.engine_config), values, flags)
    cfg_dir = run_dir() / "config"          # not run/*.json: those are bay state files
    cfg_dir.mkdir(exist_ok=True)
    path = cfg_dir / f"{recipe.name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    tmp.replace(path)
    return base + config.expand(eng.server, {**values, "engine_config": str(path)})


def _save(state):
    p = run_dir() / f"{state['recipe']}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.chmod(tmp, 0o600)          # holds the bay's API key
    tmp.replace(p)


def wait_ready(name, timeout_s=900):
    """Wait for a bay another process is starting. Returns it when healthy, None if it went away."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        b = bay(name)
        if not b or b.get("ready"):
            return b
        time.sleep(0.5)
    return None


def up(name, profile_name=None, gpus=None, wait_s=None, log=print):
    r = config.recipe(name)
    prof = r.profile(profile_name)
    eng = config.engines().get(r.engine)
    if not eng:
        raise config.ConfigError(f"{name}: unknown engine '{r.engine}'")
    if wait_s is None:
        wait_s = r.start_timeout_s
    if (b := bay(name)):
        if b["profile"] == prof.name:
            return b
        raise RuntimeError(f"{name} is already up with profile {b['profile']}; hangar down {name} first")
    if not eng.command:
        binary = eng.src(r.commit) / eng.binary
        if not binary.exists():
            raise RuntimeError(f"{eng.name} not built: hangar setup {name}")
    for spec in r.files.values():
        if not spec.local(r.store).exists():
            raise RuntimeError(f"{spec.role} not downloaded: hangar setup {name}")
    for st in r.prepare:
        if not (r.model_dir() / (st.out + ".ok")).exists():
            raise RuntimeError(f"{st.out} not prepared: hangar setup {name}")
    if r.gpus == 0:
        gpus = []
    else:
        gpus = gpus if gpus is not None else pick_gpus(r)
        if not gpus:
            raise RuntimeError(f"no free GPU for {name} (needs {r.gpus} card(s) with {r.min_vram_mib} MiB); "
                               f"running: {', '.join(b['recipe'] for b in bays()) or 'nothing'}")
        ok, used = gpu.wait_free(gpus, HEADROOM_MIB, timeout_s=int(os.environ.get("HANGAR_FREE_TIMEOUT", 120)))
        if not ok:
            raise RuntimeError(f"GPU(s) {gpus} not free: {used} MiB in use (> {HEADROOM_MIB}). Another process holds "
                               f"the card; some engines start in a slow mode if it isn't empty. "
                               f"Set HANGAR_HEADROOM_MIB if your desktop runs on it.")
    port = _free_port()
    cmd = argv(r, prof, eng, port)
    env = {**os.environ, **r.env}
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    key = secrets.token_hex(24) if eng.api_key_env else ""
    if key:
        env[eng.api_key_env] = key
    logf = run_dir() / f"{name}.log"
    where = f"gpu {gpus}" if gpus else "remote"
    with open(logf, "ab") as lf:
        lf.write(f"\n=== {time.strftime('%F %T')} hangar up {name} [{prof.name}] {where} port {port}\n"
                 f"{' '.join(cmd)}\n".encode())
        lf.flush()
        cwd = None if eng.command else eng.src(r.commit)
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                             start_new_session=True, cwd=cwd)
    st = _proc_stat(p.pid)
    state = dict(recipe=name, profile=prof.name, ctx=prof.ctx, pid=p.pid, proc_start=st[1] if st else None,
                 port=port, gpus=gpus, engine=eng.name, commit=r.commit, started=time.time(), log=str(logf),
                 key=key, ready=False)
    _save(state)
    url = f"http://127.0.0.1:{port}{eng.health}"
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if p.poll() is not None:
            (run_dir() / f"{name}.json").unlink(missing_ok=True)
            raise RuntimeError(f"{name} exited during start (code {p.returncode}); see {logf}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    state["ready"] = True
                    _save(state)
                    log(f"up: {name} [{prof.name}, {prof.ctx} ctx] on {where}, port {port}")
                    return state
        except OSError:
            pass
        time.sleep(1)
    down(name)
    raise RuntimeError(f"{name} not healthy after {wait_s}s; see {logf}")


def down(name, wait_s=60):
    b = bay(name)
    path = run_dir() / f"{name}.json"
    if not b:
        path.unlink(missing_ok=True)
        return False
    pid = b["pid"]
    for sig, wait in ((signal.SIGTERM, wait_s), (signal.SIGKILL, 5)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        end = time.time() + wait
        while time.time() < end and _alive(pid):
            time.sleep(0.25)
        if not _alive(pid):
            break
    try:
        os.killpg(pid, signal.SIGKILL)   # anything the server spawned that outlived it
    except (ProcessLookupError, PermissionError):
        pass
    try:
        os.waitpid(pid, os.WNOHANG)   # reap if it was our child (in-process proxy starts)
    except ChildProcessError:
        pass
    path.unlink(missing_ok=True)
    return True
