"""Recipes (one per model) and engines (one per inference server), read from TOML."""
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("HANGAR_HOME", ROOT / "work"))
RECIPES = Path(os.environ.get("HANGAR_RECIPES", ROOT / "recipes"))
ENGINES = Path(os.environ.get("HANGAR_ENGINES", ROOT / "engines"))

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
    configure: list
    build: list
    server: list
    health: str = "/health"
    api_key_env: str = ""   # env var the server reads its API key from; hangar sets a random one per bay
    command: list = field(default_factory=list)  # tests/dev: run this instead of a built binary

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

    def local(self, recipe):
        # Keep the upstream file name: split GGUFs must sit side by side under their own names.
        name = Path(self.path or self.url.split("?")[0]).name
        return HOME / "models" / recipe / name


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


def engines():
    out = {}
    for p in sorted(ENGINES.glob("*.toml")):
        d = _load(p)
        e = Engine(name=d["name"], repo=d.get("repo", ""), binary=d.get("binary", ""),
                   configure=d.get("configure", []), build=d.get("build", []), server=d["server"],
                   health=d.get("health", "/health"), api_key_env=d.get("api_key_env", ""),
                   command=d.get("command", []))
        if e.repo and not e.repo.startswith("https://"):
            raise ConfigError(f"{p}: repo must be an https URL")
        out[e.name] = e
    return out


def recipe(name):
    if not NAME_RX.match(name or ""):
        raise ConfigError(f"bad recipe name: {name!r}")
    p = RECIPES / f"{name}.toml"
    if not p.exists():
        raise ConfigError(f"no recipe '{name}' in {RECIPES} (have: {', '.join(recipe_names())})")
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
    r = Recipe(name=name, engine=d["engine"], commit=d["commit"], files=files, flags=serve.get("flags", []),
               profiles=profiles, default_profile=default, env=env, gpus=int(d.get("gpus", 1)),
               min_vram_mib=int(d.get("min_vram_mib", 0)), fit=d.get("fit", {}))
    r.profile()  # default must exist
    return r


def recipe_names():
    return sorted(p.stem for p in RECIPES.glob("*.toml"))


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
