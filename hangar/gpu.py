"""What GPUs are there, how much memory is free, and waiting for a card to be empty."""
import os
import subprocess
import time
from dataclasses import dataclass


@dataclass
class GPU:
    index: int
    name: str
    total_mib: int
    used_mib: int
    cc: str = ""          # compute capability, e.g. "8.6"
    power_limit_w: float = 0.0

    @property
    def free_mib(self):
        return self.total_mib - self.used_mib


def gpus():
    """All NVIDIA GPUs. HANGAR_FAKE_GPUS="24576:0,24576:500" fakes them (total:used MiB) for tests."""
    fake = os.environ.get("HANGAR_FAKE_GPUS")
    if fake is not None:
        out = []
        for i, part in enumerate(x for x in fake.split(",") if x):
            total, used = part.split(":")
            out.append(GPU(i, "fake", int(total), int(used), "8.6", 350.0))
        return out
    try:
        txt = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,compute_cap,power.limit",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in txt.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        try:
            pl = float(f[5])
        except ValueError:
            pl = 0.0
        out.append(GPU(int(f[0]), f[1], int(f[2]), int(f[3]), f[4], pl))
    return out


def problem():
    """nvidia-smi's own error if it can't talk to the driver (e.g. after a driver update without a reboot), else ''."""
    if os.environ.get("HANGAR_FAKE_GPUS") is not None:
        return ""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as e:
        return str(e)
    return "" if r.returncode == 0 else (r.stdout + r.stderr).strip()


def cuda_arch():
    """CMake CUDA arch for the cards present (e.g. 86 for a 3090). HANGAR_CUDA_ARCH overrides it, e.g. to build
    while the driver is unavailable."""
    if arch := os.environ.get("HANGAR_CUDA_ARCH"):
        return arch
    caps = sorted({g.cc.replace(".", "") for g in gpus() if g.cc})
    if not caps:
        raise SystemExit(f"can't detect the GPU's CUDA arch ({problem() or 'no GPU found'}); "
                         f"set HANGAR_CUDA_ARCH, e.g. 86 for an RTX 3090")
    return ";".join(caps)


def wait_free(indexes, max_used_mib, timeout_s=120, poll_s=2):
    """Wait until every GPU in `indexes` uses at most max_used_mib (a server that just exited can take seconds to
    release memory, and some engines start in a slow mode if the card isn't empty). Returns (ok, {index: used})."""
    deadline = time.time() + timeout_s
    while True:
        used = {g.index: g.used_mib for g in gpus() if g.index in indexes}
        if used and all(u <= max_used_mib for u in used.values()):
            return True, used
        if time.time() >= deadline:
            return False, used
        time.sleep(poll_s)
