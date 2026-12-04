"""Minimal GGUF header reader: metadata and tensor sizes, without loading weights.

Tensor sizes come from the gaps between tensor offsets, so no table of quantization block sizes is needed.
Split models: pass every part; sizes are summed and metadata is taken from the first part.
"""
import re
import struct
from pathlib import Path

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
MAX_ARRAY = 1 << 24


class GGUFError(Exception):
    pass


class _R:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("truncated header")
        return struct.unpack(fmt, b)[0]

    def string(self):
        n = self.take("<Q")
        if n > 1 << 20:
            raise GGUFError("string too long")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, t):
        if t in _SCALARS:
            return self.take(_SCALARS[t])
        if t == STRING:
            return self.string()
        if t == ARRAY:
            it, n = self.take("<I"), self.take("<Q")
            if n > MAX_ARRAY:
                raise GGUFError("array too long")
            if it in _SCALARS and n > 4096:   # big arrays (token lists, scores): skip the bytes, keep the length
                self.f.seek(struct.calcsize(_SCALARS[it]) * n, 1)
                return _Skipped(n)
            return [self.value(it) for _ in range(n)]
        raise GGUFError(f"unknown value type {t}")


class _Skipped(list):
    def __init__(self, n):
        super().__init__()
        self.n = n


def read(path):
    """Returns (metadata dict, {tensor name: bytes})."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise GGUFError(f"{path.name}: not a GGUF file")
        r = _R(f)
        version = r.take("<I")
        if version < 2:
            raise GGUFError(f"{path.name}: GGUF v{version} not supported")
        n_tensors, n_kv = r.take("<Q"), r.take("<Q")
        meta = {}
        for _ in range(n_kv):
            k = r.string()
            meta[k] = r.value(r.take("<I"))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.take("<I")
            for _ in range(nd):
                r.take("<Q")
            r.take("<I")  # ggml type
            infos.append((name, r.take("<Q")))
        align = int(meta.get("general.alignment", 32))
        start = (f.tell() + align - 1) // align * align
        end = path.stat().st_size
    sizes = {}
    order = sorted(infos, key=lambda x: x[1])
    for i, (name, off) in enumerate(order):
        nxt = order[i + 1][1] if i + 1 < len(order) else end - start
        sizes[name] = max(0, nxt - off)
    return meta, sizes


def read_all(paths):
    meta, sizes = {}, {}
    for i, p in enumerate(paths):
        m, s = read(p)
        if i == 0:
            meta = m
        sizes.update(s)
    return meta, sizes


def split_parts(first):
    """All parts of a split GGUF (…-00001-of-00003.gguf), or just the file."""
    first = Path(first)
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    total = int(m.group(3))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, total + 1)]
