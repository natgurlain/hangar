# hangar

Serve open models on your own GPUs, behind one OpenAI-compatible endpoint.

Each model is a **recipe**: one TOML file that pins the inference engine to a commit, pins every file with its
sha256, and says how to start it (flags, context profiles, what stays in system RAM). Models wait **parked** until a
request names them. hangar then puts the model in a **bay** (a free GPU) and starts it. If no GPU is free, it stops the
least recently used model that isn't held. Your tools see one URL, and the model field picks the model.

```
   your tools ──► hangar serve (127.0.0.1:8081/v1) ──► bay GPU 0: inkling-2-mini   (llamAmpere)
                                                   └► bay GPU 1: qwen4-35b-a3b    (Strata)
```

There are no dependencies beyond Python 3.11+, git, cmake and the CUDA toolkit. It needs no Docker and no daemon
manager, and it binds to localhost only.

## Quick start

```bash
uv tool install git+https://github.com/natgurlain/hangar   # or: git clone ... && cd hangar, then ./hangar.sh instead of hangar
hangar doctor                      # driver, toolkit, GPUs, recipes
hangar setup qwen4-35b-a3b         # build the pinned Strata, download + verify ~34 GB, convert
hangar fit qwen4-35b-a3b           # how much context fits on your card
hangar install-service             # http://127.0.0.1:8081/v1, kept running by systemd (or: hangar serve)
```

An installed hangar keeps models and state in `~/.local/share/hangar` (`HANGAR_HOME`); a checkout keeps them in
`work/`. Your own recipes and engines go in `~/.config/hangar/recipes` and `~/.config/hangar/engines` (`HANGAR_CONFIG`):
they add to the bundled ones, a file with the same name replaces a bundled one, and upgrades never touch them.

Then point any OpenAI client at it:

```bash
curl -s 127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}'
```

The first request to a parked model waits while it loads. That takes tens of seconds, and longer on the first read
from disk.

## Commands

| Command | What it does |
|---|---|
| `ls` | recipes, their profiles, and which are up |
| `setup <model>` | builds the pinned engine for your card's CUDA arch and downloads every file (resumable, checksummed, no Hugging Face client needed) |
| `up <model> [profile] [--gpu 0,1]` | starts a model without the proxy. It waits for the GPU to be empty first. |
| `down <model>\|all` | stops it, and anything it spawned |
| `status` | GPUs, memory, power limit, what's in each bay, and the endpoint's requests and queues |
| `log <model>` | follows the model server's log |
| `fit <model>` | estimates the largest context that fits, from the GGUF headers (see below) |
| `serve [--port 8081]` | the endpoint; swaps models on request |
| `hold <model>` / `release <model>` | keeps a model from being swapped out, e.g. during a long agent run |
| `doctor` | checks tools, GPUs and recipes |
| `install-service [--port 8081]` / `uninstall-service` | runs `serve` under systemd: restarted if it crashes, started at boot |
| `upgrade` | updates hangar: `git pull` for a checkout, `uv tool upgrade` for an install |

Several agents can share one model. For an engine that runs one request at a time (`serial = true`, e.g. Strata),
the proxy sends requests on one at a time, first come first served. A streaming request that waits longer than 15 s
gets its response headers and a keepalive comment every 15 s, so clients don't time out while it waits its turn.

`/v1/models` lists every recipe as `up` or `parked`. Engine endpoints such as `/props` pass through: name the model
with `?model=`, or leave it out when only one model is up. GET requests never start a model; only a POST does.

**Security model.** The endpoint answers only requests whose `Host` and `Origin` are localhost, and it refuses
cross-site browser requests. That stops web pages and DNS rebinding from driving your GPU. Each bay's engine port gets
a random API key that only the proxy knows, so the internal ports can't be used directly.

**From your other machines.** hangar listens on localhost only and has no password, so put a private network in
front of it. With Tailscale, allow the machine's name and forward the port to your tailnet:

```sh
HANGAR_ALLOWED_HOSTS=gpubox hangar install-service --port 8081   # comma-separated, exact names
sudo tailscale serve --bg --tcp 8081 tcp://127.0.0.1:8081
```

Clients then use `http://gpubox:8081/v1`. Every device that can reach the port can use your models.

## Running it unattended

* **Service.** `hangar install-service` writes two systemd user units. `hangar.socket` holds the port and
  `hangar.service` runs `serve` with `Restart=always`. For it to start at boot and keep running after you log out, run
  `sudo loginctl enable-linger $USER` once. Logs: `journalctl --user -u hangar -f`.
* **Restarts drop nothing.** `systemctl --user restart hangar` (after an upgrade, say) sends SIGTERM. The proxy stops
  accepting connections and lets the requests in progress finish (`HANGAR_DRAIN_S`, default 900 s). New connections
  wait in the socket, which systemd keeps open, until the new process takes them. The models keep running throughout
  (`KillMode=process`), with their caches.
* **Watchdog.** Every 30 s `serve` checks each model. If its server exited, hangar cleans up the server and anything it
  left running on the GPU. If its health check fails 3 times in a row, hangar stops it. Either way, the next request
  starts it again.
* **Swap protection.** A model that answered a request in the last `HANGAR_MIN_RESIDENCY_S` seconds (default 300)
  isn't stopped to make room for another. The other request gets a 503 that says which model is busy and for how
  long, instead of both thrashing the card. `hold` pins a model indefinitely.
* **Queues and keepalives.** For an engine that runs one request at a time (`serial = true`, e.g. Strata), the proxy
  sends requests on one at a time, first come first served. A streaming request that waits longer than 15 s gets its
  response headers, then a keepalive comment every 15 s, so clients don't time out while it waits its turn.
* **What happened.** Each request is one JSON line in `$HANGAR_HOME/requests.jsonl`: model, time waiting for a turn,
  time to first byte, duration, status, bytes, and the token counts the engine reports (prompt, cached, completion).
  Nothing from the request's content is stored. `GET /metrics` has the same data as Prometheus counters, plus queue
  depth, requests in flight, swaps and watchdog actions. `GET /hangar/status` and `hangar status` show the queues.
* **Smoke test** against the real thing: `python tests/smoke.py --url http://127.0.0.1:8081`. It checks the
  endpoint, its security checks, a streamed and a plain completion, status and metrics. `--swap` also starts every
  other recipe.

## Recipes

```toml
name = "qwen4-35b-a3b"
engine = "llamacpp"
commit = "731c011799cf4944c5655e333ff055c5b6a29902"   # pinned: v1.1.1

[files]   # every file pinned by repo revision and sha256
model  = { hf = "unsloth/Qwen4-35B-A3B-GGUF", rev = "85a5…", path = "UD-IQ4_XS/…-00001-of-00002.gguf", sha256 = "513d…" }
engram = { hf = "unsloth/Qwen4-35B-A3B-GGUF", rev = "85a5…", path = "UD-IQ4_XS/…-00002-of-00002.gguf", sha256 = "419b…" }

[serve]
flags = ["-ot", "per_layer_token_embd=CPU", "--spec-type", "draft-mtp", "--mmproj", "{file:mmproj}", "..."]
default_profile = "128k"

[profiles.128k]
ctx = 131072
[profiles.256k]
ctx = 262144
flags = ["--n-cpu-moe", "4"]

[fit]
full_attn_every = 4                    # hybrid attention: only 1 layer in 4 keeps a KV cache
cpu_tensors = ["per_layer_token_embd"] # stays in system RAM
kv_type = "q8_0"
```

`{file:<role>}` becomes the downloaded path and `{ctx}` the profile's context. A placeholder hangar doesn't know is an
error, not passed through. Engines (`engines/*.toml`) say how to build and start each server. Several commits of one
engine can live side by side, in `work/engines/<engine>-<commit>/`.

Four more pieces, used by the Strata recipe:

* **`store`**: the folder under `work/models/` that holds a recipe's files. Recipes of the same model share one, so
  `qwen4-35b-a3b` (Strata) and `qwen4-35b-a3b-llamacpp` use one 34 GB download.
* **`[[prepare]]`** steps: commands `setup` runs after the downloads, each making one file or folder (`out`) inside
  the store. The output's `.ok` marker holds the hash of the command, so a step reruns only when its output is missing
  or its command changed. `{python}` is the engine's venv, `{src}` its source tree, `{dir}` the store.
* **Engines configured by a JSON file**: an engine's `[config]` table is a template hangar fills and writes for each
  bay, passed to the server as `{engine_config}`. A list item `"{args}"` becomes the recipe's and profile's flags, and
  a recipe's `[serve.config]` is merged over the template.
* **`[patches]`** in an engine file: fixes a pinned commit doesn't have yet, as patch files per full commit sha. `setup`
  applies them after the checkout, and builds again when they change.

**Recipes and engines are code.** They choose what gets built and run on your machine. Only use ones you've read.
hangar refuses unpinned commits, non-https sources, and loader variables (`LD_*`, `DYLD_*`) in `env`, but it can't
make an untrusted recipe safe.

**Recipes included:**

| Model | Engine | Card | Status |
|---|---|---|---|
| `inkling-2-mini` | llamAmpere v0.7.5 | 24 GB | measured through hangar on an RTX 3090: 384K context on the card (23.1 GB used), 172 tok/s on code with the drafter, cold start 34 s, restart 7.5 s ([inkling-3090](https://github.com/natgurlain/inkling-3090)) |
| `qwen4-35b-a3b` | [Strata `qwen4-opt`](https://github.com/alesha-pro/Strata) | 24 GB | measured on an RTX 3090: **256K profile** 293.8 tok/s on code, 251.1 on prose with MTP (186.0 with every drafter off), 24.0 GB used, images on a CPU encoder; **512K profile** 246.0 / 195.0 |
| `qwen4-35b-a3b-llamacpp` | llama.cpp v1.1.1 | 24 GB | measured on an RTX 3090: **128K profile** 163.7 tok/s on code, 139.1 on prose (23.1 GB used); **256K profile** 110.9 / 86.2 (8 expert layers in RAM) |

All Qwen4 numbers: MTP on unless noted, thinking off, 512-token answers, median of 6, same client and prompts.
Strata's README claims 319.6 / 288.8 tok/s (code / prose) and 181.4 with MTP off; we measured below its MTP numbers
and above its MTP-off number.

## Fit: how much context fits

`hangar fit` reads the GGUF headers. It doesn't load any weights, and needs only the downloaded files.

* **GPU weights:** every tensor, plus drafter files, minus what stays in system RAM: the token embedding table
  (llama.cpp always keeps it on the CPU) and the tensors the recipe lists.
* **KV cache per token:** layers with a KV cache × KV heads × (key + value dim) × bytes per element of the cache
  type. In hybrid models (linear attention plus every Nth layer full attention), only the full-attention layers
  grow with context. That's why Qwen4 needs about a quarter of the cache of a dense model with the same layout.
  Sliding-window layers (Inkling 2, Gemma 3) cache only their last `sliding_window` tokens, a fixed cost read from
  the GGUF.
* **Context:** (card memory − headroom − GPU weights − compute buffer) ÷ KV per token, rounded down to 4096.

It's an estimate, because engines add buffers of their own. On an RTX 3090 with Inkling 2 Mini, `fit` says
376,832 tokens; the engine actually fit 393,216, so the estimate is about 4% on the safe side. Use it to choose a profile, then check with a real start
(`hangar up`, `hangar log`).

## Notes for RTX 3090 and other consumer cards

* **Start on an empty card.** hangar waits until the GPU uses at most `HANGAR_HEADROOM_MIB` (default 768) before
  starting a model. A server that just exited can hold memory for seconds, and some engines start in a slow mode
  if memory isn't free. If the card also drives your desktop, raise the headroom.
* **One slot is faster for agents.** On a 3090 with Inkling 2 Mini, one slot gave 113–119 tok/s combined for two
  agents, against 94–96 with two slots, and two slots also cut context to 128K.
* **Drafters depend on context.** Copy-first drafting fits only up to 256K on 24 GB. At 1M, Inkling runs without a
  drafter. Drafting speeds up code about 1.3–1.5× and edits about 2×, and makes prose 6–13% slower.
* **Engines are built for your card**: `CMAKE_CUDA_ARCHITECTURES` comes from `nvidia-smi` (sm86 on a 3090). Set
  `HANGAR_CUDA_ARCH=86` to build while the driver is unavailable, for example after a driver update that needs a
  reboot (`hangar doctor` reports that case).
* `status` shows each card's power limit. Benchmark numbers mean little without it.

## Remote GPU box

hangar binds to 127.0.0.1 only. To reach it from a laptop:

```bash
ssh -N -L 8081:127.0.0.1:8081 your-gpu-box
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests need no GPU and no network. They use fake GPUs (`HANGAR_FAKE_GPUS`), a fake engine and a synthetic GGUF
file. They cover:

* starting and swapping models: requests that arrive while a model is still loading, holds, two GPUs, the busy-card
  guard, and never evicting for a model that can't fit anyway
* the endpoint's host, origin and API-key checks
* first-come-first-served queues, keepalives for queued streams, swap protection
* the request log, `/metrics`, `/hangar/status`
* the watchdog (an engine that died, one whose health check fails), graceful shutdown, and a restart under systemd
  socket activation that loses no request
* the service units, user recipes and engines, and what the package ships
* downloads: resume, connections cut mid-download, checksums
* the fit math

## Roadmap

* Automatic profile choice from `fit`, calibrated against real starts
* maya-ik2 adapter; long-context and multi-agent benchmark suites (from inkling-3090)
* Unloading a model after it sits idle
* Splitting one model across GPUs; profiles for 16 GB and 48 GB cards
* vLLM and exllama adapters

## License

MIT
