"""`hangar fit`: how much context fits on a card, from the GGUF files and the recipe.

  GPU weights   = all tensors of the model files, minus those that stay in system RAM: the token embedding table
                  (llama.cpp always keeps it on the CPU) and the recipe's fit.cpu_tensors; plus draft model files
  KV per token  = full-attention layers x KV heads x (key dim + value dim) x bytes per element of the KV type
  context       = (card memory - headroom - GPU weights - compute buffer) / KV per token

Hybrid models (Qwen4, Qwen3-Next style): linear-attention layers keep a fixed-size state, not a per-token cache,
so only the full-attention layers count. Sliding-window layers (attention.sliding_window_pattern, e.g. Inkling 2,
Gemma 3) cache only the last `sliding_window` tokens: a fixed cost, not a per-token one. The recipe says which layers those are (fit.full_attn_every) when the
GGUF doesn't. This is an estimate: engines add buffers of their own. Treat the result as a starting profile and
check it against a real start (the engine's log prints its buffer sizes).
"""
import re

from . import config, gguf

KV_BYTES = {"f16": 2.0, "bf16": 2.0, "f32": 4.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
            "q4_1": 20 / 32, "q4_0": 18 / 32}
GPU_ROLES_EXTRA = ("draft",)          # files besides the model that sit on the GPU
MIB = 1 << 20


def _num(meta, key, default=None):
    v = meta.get(key, default)
    if isinstance(v, list) and not isinstance(v, gguf._Skipped):
        nz = [x for x in v if x]
        return max(nz) if nz else default
    return v


def model_shape(meta, fit_cfg):
    arch = meta.get("general.architecture", "")
    p = f"{arch}."
    layers = int(_num(meta, p + "block_count", 0) or 0)
    heads = int(_num(meta, p + "attention.head_count", 0) or 0)
    kv_heads = int(_num(meta, p + "attention.head_count_kv", heads) or heads)
    emb = int(_num(meta, p + "embedding_length", 0) or 0)
    k_len = int(_num(meta, p + "attention.key_length", 0) or (emb // heads if heads else 0))
    v_len = int(_num(meta, p + "attention.value_length", 0) or k_len)
    def per_layer(key):
        v = meta.get(p + key)
        return v if isinstance(v, list) and not isinstance(v, gguf._Skipped) and len(v) == layers else None

    has_kv = [bool(x) for x in per_layer("attention.head_count_kv") or [1] * layers]  # zero: no KV cache
    swa = per_layer("attention.sliding_window_pattern")                                # true: sliding window
    if swa is None and isinstance(pat := meta.get(p + "attention.sliding_window_pattern"), int) and pat > 1:
        swa = [(i + 1) % pat != 0 for i in range(layers)]                              # every Nth layer is full
    window = int(_num(meta, p + "attention.sliding_window", 0) or 0)
    if swa is not None and window:
        full = sum(1 for kv, s in zip(has_kv, swa) if kv and not s)
        swa_layers = sum(1 for kv, s in zip(has_kv, swa) if kv and s)
    elif not all(has_kv):
        full, swa_layers = sum(has_kv), 0
    else:
        every = int(fit_cfg.get("full_attn_every") or _num(meta, p + "full_attention_interval", 1) or 1)
        full, swa_layers = (layers // every if every > 1 else layers), 0
    ctx_max = int(_num(meta, p + "context_length", 0) or 0)
    return dict(arch=arch, layers=layers, full_attn_layers=full, swa_layers=swa_layers, window=window,
                kv_heads=kv_heads, k_len=k_len, v_len=v_len, ctx_max=ctx_max)


def estimate(recipe, vram_mib, headroom_mib=768, compute_mib=None, kv_type=None, slots=1):
    files = {role: gguf.split_parts(spec.local(recipe.store or recipe.name)) for role, spec in recipe.files.items()
             if (spec.path or spec.url).endswith(".gguf")}
    if "model" not in files:
        raise config.ConfigError(f"{recipe.name}: no GGUF 'model' file")
    for paths in files.values():
        for p in paths:
            if not p.exists():
                raise config.ConfigError(f"{p.name} not downloaded yet: hangar setup {recipe.name}")
    # metadata comes from the first path, which must be the model's first part
    paths = list(dict.fromkeys(files["model"] + files.get("engram", [])))
    meta, sizes = gguf.read_all(paths)
    cpu_rx = [re.compile(x) for x in [r"^token_embd\.weight$", *recipe.fit.get("cpu_tensors", [])]]
    on_cpu = sum(s for n, s in sizes.items() if any(r.search(n) for r in cpu_rx))
    weights = sum(sizes.values()) - on_cpu
    extra = 0
    for role in GPU_ROLES_EXTRA:
        for p in files.get(role, []):
            extra += p.stat().st_size
    shape = model_shape(meta, recipe.fit)
    kv_type = kv_type or recipe.fit.get("kv_type", "f16")
    per_token = shape["full_attn_layers"] * shape["kv_heads"] * (shape["k_len"] + shape["v_len"]) * KV_BYTES[kv_type]
    # sliding-window layers: a fixed cache of window + one micro-batch of tokens per slot
    swa_fixed = shape["swa_layers"] * shape["kv_heads"] * (shape["k_len"] + shape["v_len"]) * KV_BYTES[kv_type] \
        * (shape["window"] + int(recipe.fit.get("ubatch", 1024))) * slots
    compute = (compute_mib if compute_mib is not None else int(recipe.fit.get("compute_mib", 1024))) * MIB
    budget = vram_mib * MIB - headroom_mib * MIB - weights - extra - compute - swa_fixed
    ctx = int(budget // (per_token * slots)) if per_token and budget > 0 else 0
    ctx = ctx // 4096 * 4096
    if shape["ctx_max"]:
        ctx = min(ctx, shape["ctx_max"])
    return dict(shape, weights_gpu_mib=round(weights / MIB), weights_cpu_mib=round(on_cpu / MIB),
                extra_gpu_mib=round(extra / MIB), compute_mib=round(compute / MIB), headroom_mib=headroom_mib,
                kv_type=kv_type, kv_bytes_per_token=round(per_token), swa_fixed_mib=round(swa_fixed / MIB), budget_mib=round(budget / MIB),
                max_ctx=max(0, ctx), vram_mib=vram_mib)
