"""`hangar setup <recipe>`: build the pinned engine, download and verify every file.

Downloads are plain HTTPS with resume (no Hugging Face client, so no Xet backend to stall), retried, and checked
against the recipe's sha256. A verified file gets a `.ok` marker so re-runs skip it.

Large files are fetched over several connections at once (HANGAR_DL_CONNS, default 4): Hugging Face's CDN gives one
connection about 2-3 MB/s, so on a faster line one stream leaves most of it idle. Each connection fills its own byte
range of the preallocated `.part` file, and `<file>.part.ranges` records how far each got, so an interrupted parallel
download resumes where every range stopped.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

from . import config, gpu

CHUNK = 8 << 20


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


CONNS = int(os.environ.get("HANGAR_DL_CONNS", 4))
MIN_PARALLEL = int(os.environ.get("HANGAR_DL_MIN_PARALLEL", 256 << 20))   # smaller remainders: one connection


def _request(url, start=None, end=None):
    """A GET for bytes [start, end) (end None: to the end of the file)."""
    req = urllib.request.Request(url, headers={"User-Agent": "hangar/0.1"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-" + ("" if end is None else str(end - 1)))
    tok = os.environ.get("HF_TOKEN")
    if tok and url.startswith("https://huggingface.co/"):
        # unredirected: Hugging Face redirects to a CDN, which must not see the token
        req.add_unredirected_header("Authorization", f"Bearer {tok}")
    return urllib.request.urlopen(req, timeout=60)


def _total_size(url):
    """The file's size if the server serves byte ranges, else None."""
    with _request(url, 0, 1) as r:
        m = re.match(r"bytes 0-0/(\d+)$", r.headers.get("Content-Range") or "")
        return int(m.group(1)) if r.status == 206 and m else None


def _get_parallel(url, part, total, conns, log):
    """Fill `part` (preallocated to `total`) over several connections; `.ranges` remembers each one's progress."""
    state = part.with_name(part.name + ".ranges")
    if state.exists():
        ranges = json.loads(state.read_text())
    else:                                       # start, or continue a one-connection download that got this far
        have = part.stat().st_size if part.exists() else 0
        step = -(-(total - have) // conns)
        ranges = [[s, min(s + step, total)] for s in range(have, total, step)]
        with open(part, "ab") as f:
            f.truncate(total)
    lock = threading.Lock()

    def save():
        tmp = state.with_name(state.name + ".tmp")
        tmp.write_text(json.dumps(ranges))
        tmp.replace(state)

    save()
    fd = os.open(part, os.O_WRONLY)
    errors = []

    def work(rg):
        try:
            with _request(url, rg[0], rg[1]) as r:
                if r.status != 206:
                    raise OSError(f"server ignored the byte range (HTTP {r.status})")
                while rg[0] < rg[1] and (b := r.read(min(CHUNK, rg[1] - rg[0]))):
                    os.pwrite(fd, b, rg[0])
                    with lock:
                        rg[0] += len(b)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            errors.append(e)

    try:
        threads = [threading.Thread(target=work, args=(rg,), daemon=True) for rg in ranges if rg[0] < rg[1]]
        for t in threads:
            t.start()
        last = time.time()
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
            with lock:
                save()
            if time.time() - last > 15:
                last = time.time()
                left = sum(e - s for s, e in ranges)
                log(f"  {(total - left) / 1e9:.1f} / {total / 1e9:.1f} GB  ({len(threads)} connections)")
        with lock:
            save()
    finally:
        os.close(fd)
    left = sum(e - s for s, e in ranges)
    if left:
        raise errors[0] if errors else OSError(f"{left} bytes still missing")


def _get(url, dst_part, log):
    have = dst_part.stat().st_size if dst_part.exists() else 0
    with _request(url, have if have else None) as r:
        if have and r.status != 206:      # server ignored the range: start over
            have = 0
        length = r.headers.get("Content-Length")
        total = have + int(length) if length else None
        mode = "ab" if have else "wb"
        last = time.time()
        with open(dst_part, mode) as f:
            while b := r.read(CHUNK):
                f.write(b)
                have += len(b)
                if time.time() - last > 15:
                    last = time.time()
                    log(f"  {have / 1e9:.1f} / {(total or 0) / 1e9:.1f} GB")
    if total is not None and have < total:   # connection closed early: keep the partial and resume
        raise OSError(f"short read: {have} of {total} bytes")


def fetch(spec, recipe_name, log=print, tries=10):
    dst = spec.local(recipe_name)
    ok = dst.with_name(dst.name + ".ok")
    if dst.exists() and ok.exists() and ok.read_text().strip() == spec.sha256:
        log(f"ok    {spec.role}: {dst.name}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    if dst.exists() and not part.exists():
        dst.rename(part)  # unverified leftover: verify it as a partial download
    state = part.with_name(part.name + ".ranges")
    for i in range(1, tries + 1):
        try:
            url = spec.source_url()
            log(f"get   {spec.role}: {url}")
            total = _total_size(url) if CONNS > 1 else None
            have = part.stat().st_size if part.exists() else 0
            if state.exists() and total is None:
                raise SystemExit(f"{spec.role}: the server stopped serving byte ranges; delete {part} and retry")
            if state.exists() or (total is not None and total - have >= MIN_PARALLEL):
                _get_parallel(url, part, total, CONNS, log)
            else:
                _get(url, part, log)
            break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                raise SystemExit(f"{spec.role}: HTTP {e.code} for {spec.source_url()} (gated repo? set HF_TOKEN)")
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:  # already complete
                break
            log(f"  retry {i}/{tries}: {e}")
            time.sleep(min(60, 5 * i))
    else:
        raise SystemExit(f"{spec.role}: download failed after {tries} tries")
    log(f"check {spec.role}")
    got = sha256(part)
    state.unlink(missing_ok=True)
    if got != spec.sha256:
        part.unlink()
        raise SystemExit(f"{spec.role}: checksum mismatch (got {got}), deleted; run setup again")
    part.rename(dst)
    ok.write_text(spec.sha256)
    return dst


def build_engine(eng, commit, log=print):
    src = eng.src(commit)
    marker = src / ".hangar-built"
    patches = eng.patches.get(commit, [])
    # the commit, then the hash of each patch: a new, changed or dropped patch builds again (incrementally)
    built = "\n".join([commit] + [hashlib.sha256(p.read_bytes()).hexdigest() for p in patches])
    if marker.exists() and marker.read_text().strip() == built:
        log(f"ok    {eng.name} @ {commit[:12]}")
        return src
    for tool in ("git", "cmake"):
        if not shutil.which(tool):
            raise SystemExit(f"missing: {tool}")
    if not (src / ".git").exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--", eng.repo, str(src)], check=True)
    if not config.COMMIT_RX.match(commit):
        raise SystemExit(f"{eng.name}: commit must be a git sha, got {commit!r}")
    subprocess.run(["git", "-C", str(src), "fetch", "-q", "origin", commit], check=False)
    marker.unlink(missing_ok=True)
    # -f drops the patches of an earlier build
    subprocess.run(["git", "-C", str(src), "checkout", "-q", "-f", "--detach", commit, "--"], check=True)
    for p in patches:
        log(f"patch {p.name}")
        subprocess.run(["git", "-C", str(src), "apply", str(p.resolve())], check=True)
    values = {"src": str(src), "cuda_arch": gpu.cuda_arch(), "jobs": str(os.cpu_count() or 4)}
    for step in eng.steps:
        cmd = config.expand(step, values)
        log("run   " + " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=src, env=_build_env())
    marker.write_text(built)
    return src


def _build_env():
    """The environment for build and prepare steps: CUDA's bin on PATH if it isn't already (nvcc for CMake)."""
    env = dict(os.environ)
    cuda = "/usr/local/cuda/bin"
    if not shutil.which("nvcc") and os.path.isdir(cuda):
        env["PATH"] = cuda + os.pathsep + env.get("PATH", "")
    return env


def prepare(r, eng, log=print):
    """Run the recipe's [[prepare]] steps. A step reruns when its output is missing or its command changed: the
    output's `.ok` marker holds the hash of the command that made it."""
    base = r.model_dir().resolve()
    for st in r.prepare:
        out = (base / st.out).resolve()
        if base not in out.parents:
            raise SystemExit(f"{r.name}: prepare out {st.out} is outside {base}")
        cmd = config.expand(st.cmd, config.values(r, eng, out=str(out)))
        digest = hashlib.sha256(json.dumps(cmd).encode()).hexdigest()
        ok = out.with_name(out.name + ".ok")
        if out.exists() and ok.exists() and ok.read_text().strip() == digest:
            log(f"ok    {st.out}")
            continue
        ok.unlink(missing_ok=True)
        if out.is_dir() and not out.is_symlink():
            shutil.rmtree(out)
        elif out.exists() or out.is_symlink():
            out.unlink()
        out.parent.mkdir(parents=True, exist_ok=True)
        log("run   " + " ".join(cmd))
        src = eng.src(r.commit)
        subprocess.run(cmd, check=True, cwd=src if src.is_dir() else base, env=_build_env())
        if not out.exists():
            raise SystemExit(f"{r.name}: step finished but {st.out} is missing")
        ok.write_text(digest)


def setup(recipe_name, log=print):
    r = config.recipe(recipe_name)
    eng = config.engines().get(r.engine)
    if not eng:
        raise SystemExit(f"{r.name}: unknown engine {r.engine}")
    if not eng.command:
        build_engine(eng, r.commit, log)
    for spec in r.files.values():
        fetch(spec, r.store, log)
    prepare(r, eng, log)
    log(f"ready: hangar up {r.name}")
