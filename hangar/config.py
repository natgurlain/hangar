"""Recipes (one per model) and engines (one per inference server), read from TOML."""
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# A git checkout keeps recipes/, engines/ and tools/ next to the package; an installed package ships them in _data.
CHECKOUT = (ROOT / "recipes").is_dir() and (ROOT / "hangar.sh").exists()
DATA = ROOT if CHECKOUT else Path(__file__).resolve().parent / "_data"
_XDG_DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
_XDG_CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
HOME = Path(os.environ.get("HANGAR_HOME", ROOT / "work" if CHECKOUT else _XDG_DATA / "hangar"))
RECIPES = Path(os.environ.get("HANGAR_RECIPES", DATA / "recipes"))
ENGINES = Path(os.environ.get("HANGAR_ENGINES", DATA / "engines"))
# Your own recipes and engines: added to the bundled ones, and a file of the same name replaces the bundled one.
# Upgrades never touch this folder.
USER = Path(os.environ.get("HANGAR_CONFIG", _XDG_CONFIG / "hangar"))

NAME_RX = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SHA_RX = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RX = re.compile(r"^[0-9a-f]{7,40}$")


class ConfigError(Exception):
    pass


@dataclass
class Engine:
    name: str
    repo: str
    binary: str
    steps: list             # build commands, run in order inside the source tree
    server: list
    health: str = "/health"
    api_key_env: str = ""   # env var the server reads its API key from; hangar sets a random one per bay
    command: list = field(default_factory=list)  # tests/dev: run this instead of a built binary
    # For servers configured by a JSON file instead of flags: a template hangar fills and writes per bay, passed as
    # {engine_config}. A list item "{args}" becomes the recipe's and profile's flags.
    config: dict = field(default_factory=dict)
    # The server runs one request at a time and its own queue is not first come, first served: hangar's proxy sends
    # it one request at a time, in the order they arrived.
    serial: bool = False
    # Fixes not in a pinned commit yet: full commit sha -> patch files, applied in order by `hangar setup`.
    patches: dict = field(default_factory=dict)

    def src(self, commit):
        return HOME / "engines" / f"{self.name}-{commit[:12]}"


@dataclass
class FileSpec:
    role: str
    sha256: str
    hf: str = ""
    rev: str = ""
    path: str = ""
    url: str = ""

    def source_url(self):
        if self.url:
            return self.url
        return f"https://huggingface.co/{self.hf}/resolve/{self.rev}/{self.path}"

    def local(self, store):
        # Keep the upstream file name: split GGUFs must sit side by side under their own names.
        name = Path(self.path or self.url.split("?")[0]).name
        return HOME / "models" / store / name


@dataclass
class Prepare:
    """A step `hangar setup` runs after the downloads: builds `out` (a file or folder in the model's store)."""
    out: str
    cmd: list


@dataclass
class Profile:
    name: str
    ctx: int
    flags: list


@dataclass
class Recipe:
    name: str
    engine: str
    commit: str
    files: dict
    flags: list
    profiles: dict
    default_profile: str
    env: dict
    gpus: int = 1
    min_vram_mib: int = 0
    fit: dict = field(default_factory=dict)
    store: str = ""          # models/<store>/: recipes of the same model share their downloads
    prepare: list = field(default_factory=list)
    engine_config: dict = field(default_factory=dict)   # [serve.config], merged over the engine's template
    idle_timeout_s: int = 0  # watchdog stops the bay after this many idle seconds (0 = disabled)
    max_uptime_s: int = 0    # watchdog stops the bay after this many total seconds (0 = disabled)
    auto_start: bool = True  # false: POST to a parked model returns 503 instead of starting it
    prefer_when_up: str = "" # if this other recipe is up and ready, route inference requests to it instead
    start_timeout_s: int = 900
    max_completion_tokens: int = 0
    capabilities: list = field(default_factory=list)
    default_parameters: dict = field(default_factory=dict)
    mode_parameters: dict = field(default_factory=dict)

    def model_dir(self):
        return HOME / "models" / (self.store or self.name)

    def profile(self, name=None):
        name = name or self.default_profile
        if name not in self.profiles:
            raise ConfigError(f"{self.name}: no profile '{name}' (have: {', '.join(self.profiles)})")
        return self.profiles[name]


def _load(path):
    try:
        return tomllib.loads(Path(path).read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def _files(kind):
    """name -> path of every recipe or engine: the bundled ones, then the user's, which replace bundled ones."""
    out = {}
    for d in ((RECIPES if kind == "recipes" else ENGINES), USER / kind):
        for p in sorted(d.glob("*.toml")):
            out[p.stem] = p
    return out


def engines():
    out = {}
    for p in _files("engines").values():
        d = _load(p)
        steps = d.get("steps") or [s for s in (d.get("configure"), d.get("build")) if s]
        e = Engine(name=d["name"], repo=d.get("repo", ""), binary=d.get("binary", ""), steps=steps,
                   server=d["server"], health=d.get("health", "/health"), api_key_env=d.get("api_key_env", ""),
                   command=d.get("command", []), config=d.get("config", {}),
                   serial=bool(d.get("serial", False)),
                   patches={c: [p.parent / f for f in fs] for c, fs in d.get("patches", {}).items()})
        if e.repo and not e.repo.startswith("https://"):
            raise ConfigError(f"{p}: repo must be an https URL")
        out[e.name] = e
    return out


def recipe(name):
    if not NAME_RX.match(name or ""):
        raise ConfigError(f"bad recipe name: {name!r}")
    p = _files("recipes").get(name)
    if not p:
        raise ConfigError(f"no recipe '{name}' in {RECIPES} or {USER / 'recipes'} (have: {', '.join(recipe_names())})")
    d = _load(p)
    if d.get("name") != name:
        raise ConfigError(f"{p}: name must be '{name}'")
    if not COMMIT_RX.match(d.get("commit", "")):
        raise ConfigError(f"{name}: commit must be a pinned git sha")
    env = {str(k): str(v) for k, v in d.get("env", {}).items()}
    if bad := [k for k in env if k.startswith(("LD_", "DYLD_")) or k == "CUDA_VISIBLE_DEVICES"]:
        raise ConfigError(f"{name}: env may not set {', '.join(bad)}")
    files = {}
    for role, f in d.get("files", {}).items():
        if not SHA_RX.match(f.get("sha256", "")):
            raise ConfigError(f"{name}: file '{role}' needs a sha256")
        if not (f.get("url") or (f.get("hf") and f.get("rev") and f.get("path"))):
            raise ConfigError(f"{name}: file '{role}' needs hf+rev+path or url")
        if f.get("url") and not f["url"].startswith("https://"):
            raise ConfigError(f"{name}: file '{role}' url must be https")
        files[role] = FileSpec(role=role, **{k: f[k] for k in ("sha256", "hf", "rev", "path", "url") if k in f})
    serve = d.get("serve", {})
    profiles = {k: Profile(k, int(v["ctx"]), v.get("flags", [])) for k, v in d.get("profiles", {}).items()}
    if not profiles:
        raise ConfigError(f"{name}: needs at least one [profiles.*]")
    default = serve.get("default_profile") or next(iter(profiles))
    store = d.get("store", name)
    if not NAME_RX.match(store):
        raise ConfigError(f"{name}: bad store name {store!r}")
    prepare = []
    for i, st in enumerate(d.get("prepare", [])):
        out = str(st.get("out", ""))
        if not out or out.startswith("/") or ".." in Path(out).parts or not st.get("cmd"):
            raise ConfigError(f"{name}: prepare step {i + 1} needs cmd and a relative out inside the store")
        prepare.append(Prepare(out=out, cmd=[str(a) for a in st["cmd"]]))
    gpus = int(d.get("gpus", 1))
    idle_timeout_s = int(d.get("idle_timeout_s", 0))
    max_uptime_s = int(d.get("max_uptime_s", 0))
    start_timeout_s = int(d.get("start_timeout_s", 900))
    if gpus < 0 or idle_timeout_s < 0 or max_uptime_s < 0 or start_timeout_s <= 0:
        raise ConfigError(f"{name}: invalid gpus/timeout settings")
    prefer_when_up = str(d.get("prefer_when_up", "")).strip()
    if prefer_when_up and (not NAME_RX.match(prefer_when_up) or prefer_when_up == name):
        raise ConfigError(f"{name}: bad prefer_when_up {prefer_when_up!r}")
    meta = d.get("meta", {})
    max_completion_tokens = int(meta.get("max_completion_tokens", 0))
    if max_completion_tokens < 0:
        raise ConfigError(f"{name}: invalid meta.max_completion_tokens")
    capabilities = [str(c) for c in meta.get("capabilities", [])]
    raw_defaults = d.get("defaults", {})
    default_parameters = {k: v for k, v in raw_defaults.items() if not isinstance(v, dict)}
    mode_parameters = {k: dict(v) for k, v in raw_defaults.get("modes", {}).items() if isinstance(v, dict)}
    r = Recipe(name=name, engine=d["engine"], commit=d["commit"], files=files, flags=serve.get("flags", []),
               profiles=profiles, default_profile=default, env=env, gpus=gpus,
               min_vram_mib=int(d.get("min_vram_mib", 0)), fit=d.get("fit", {}), store=store, prepare=prepare,
               engine_config=serve.get("config", {}), idle_timeout_s=idle_timeout_s, max_uptime_s=max_uptime_s,
               auto_start=bool(d.get("auto_start", True)), start_timeout_s=start_timeout_s,
               prefer_when_up=prefer_when_up, max_completion_tokens=max_completion_tokens,
               capabilities=capabilities, default_parameters=default_parameters, mode_parameters=mode_parameters)
    r.profile()  # default must exist
    return r


def recipe_names():
    return sorted(_files("recipes"))


def values(recipe, eng, **extra):
    """Placeholders every template can use."""
    src = eng.src(recipe.commit)
    v = {"name": recipe.name, "src": str(src), "python": str(src / ".venv" / "bin" / "python"),
         "dir": str(recipe.model_dir()), "hangar": str(DATA), "run": str(HOME / "run")}
    v.update({f"file:{role}": str(spec.local(recipe.store or recipe.name)) for role, spec in recipe.files.items()})
    v.update(extra)
    return v


def expand_json(obj, values, args):
    """Fill a JSON-style template: every string is expanded; a list item "{args}" becomes the list `args`."""
    if isinstance(obj, dict):
        return {k: expand_json(v, values, args) for k, v in obj.items()}
    if isinstance(obj, list):
        out = []
        for a in obj:
            if a == "{args}":
                out.extend(args)
            else:
                out.append(expand_json(a, values, args))
        return out
    if isinstance(obj, str):
        return expand([obj], values)[0]
    return obj


def merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def expand(args, values):
    """Fill {placeholders} in an argv template. Unknown placeholders are an error, not passed through."""
    out = []
    for a in args:
        def sub(m):
            k = m.group(1)
            if k not in values:
                raise ConfigError(f"unknown placeholder {{{k}}} in {a!r}")
            return str(values[k])
        out.append(re.sub(r"\{([^{}]*)\}", sub, str(a)))
    return out
