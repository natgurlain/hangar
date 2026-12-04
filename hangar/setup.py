"""`hangar setup <recipe>`: build the pinned engine, download and verify every file.

Downloads are plain HTTPS with resume (no Hugging Face client, so no Xet backend to stall), retried, and checked
against the recipe's sha256. A verified file gets a `.ok` marker so re-runs skip it.
"""
import hashlib
import os
import shutil
import subprocess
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


def _get(url, dst_part, log):
    have = dst_part.stat().st_size if dst_part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "hangar/0.1"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    tok = os.environ.get("HF_TOKEN")
    if tok and url.startswith("https://huggingface.co/"):
        # unredirected: Hugging Face redirects to a CDN, which must not see the token
        req.add_unredirected_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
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
    for i in range(1, tries + 1):
        try:
            log(f"get   {spec.role}: {spec.source_url()}")
            _get(spec.source_url(), part, log)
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
    if got != spec.sha256:
        part.unlink()
        raise SystemExit(f"{spec.role}: checksum mismatch (got {got}), deleted; run setup again")
    part.rename(dst)
    ok.write_text(spec.sha256)
    return dst


def build_engine(eng, commit, log=print):
    src = eng.src(commit)
    marker = src / ".hangar-built"
    if marker.exists() and marker.read_text().strip() == commit:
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
    subprocess.run(["git", "-C", str(src), "checkout", "-q", "--detach", commit, "--"], check=True)
    values = {"src": str(src), "cuda_arch": gpu.cuda_arch(), "jobs": str(os.cpu_count() or 4)}
    for step in (eng.configure, eng.build):
        if step:
            cmd = config.expand(step, values)
            log("run   " + " ".join(cmd))
            subprocess.run(cmd, check=True)
    marker.write_text(commit)
    return src


def setup(recipe_name, log=print):
    r = config.recipe(recipe_name)
    eng = config.engines().get(r.engine)
    if not eng:
        raise SystemExit(f"{r.name}: unknown engine {r.engine}")
    if not eng.command:
        build_engine(eng, r.commit, log)
    for spec in r.files.values():
        fetch(spec, r.name, log)
    log(f"ready: hangar up {r.name}")
