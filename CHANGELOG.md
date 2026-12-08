# Changelog

## Unreleased

- `qwen4-35b-a3b`: fixes empty answers with thinking on. When the model ended its thinking right after a code block, the
  whole answer stayed in the reasoning (4 of 40 short coding requests, now 0 of 40). Upstream's fix, applied as a patch: run
  `hangar setup qwen4-35b-a3b`, then `hangar down qwen4-35b-a3b`; the next request starts it fixed.
- Engine files can list `[patches]` for a pinned commit.
- `HANGAR_ALLOWED_HOSTS`: extra names the endpoint answers to besides localhost, for use behind a private network
  such as Tailscale. hangar still listens on localhost only.
- `qwen4-35b-a3b` uses ISTA-DASLab's GSQ-RCO IQ3_XXS quant (14.0 GB on the GPU): 512k context with every expert in
  VRAM is now the default profile (21.7 GB); `256k` stays and `1m` (expert cache auto, about half the speed) is new.
  Speed matches UD-IQ4_XS except about 10% slower on copy-heavy code edits; MATH-500 466/500 vs 470 (noise).
- `qwen4-35b-a3b` moves to Strata's unified sm_86 main (`6328e2f1`) with DFlash2 drafting and prompt-lookup windows
  up to 64 tokens. On an RTX 3090 at 256k: code edits 970 / 543 tok/s (was 483 / 401), new code 377 (302), prose 266
  (250); MATH-500 unchanged at 470/500. The engine build now sets `-DSTRATA_WINDOW_MAX_T=64`. Saved conversations
  start a new folder for this pin, so long chats are read again once after the upgrade.
- `hangar down <model>` waits until the endpoint has no request running or queued for that model (up to
  `HANGAR_DRAIN_S`), so stopping it no longer cuts off a reply in progress; `--now` skips the wait.

## 0.2.0 (2026-12-05)

Running unattended.

- `hangar install-service` / `uninstall-service`: systemd user units (socket + service), restarted on crash, started
  at boot. Restarts keep the models running (`KillMode=process`).
- Graceful shutdown: on SIGTERM the proxy finishes the requests in progress (`HANGAR_DRAIN_S`). Under socket
  activation, connections that arrive during a restart wait for the new process.
- Watchdog: an engine that exited is cleaned up along with anything it left on the GPU, and one whose health check
  fails 3 times in a row is stopped. The next request starts it again.
- Swap protection: a model used in the last `HANGAR_MIN_RESIDENCY_S` seconds (default 300) isn't evicted for another.
- First-come-first-served queue for one-request-at-a-time engines (`serial = true`); keepalives for streams that wait.
- Request log (`$HANGAR_HOME/requests.jsonl`), `GET /metrics` (Prometheus), `GET /hangar/status`, and the queue in
  `hangar status`.
- Install with `uv tool install git+https://github.com/natgurlain/hangar`; recipes, engines and tools ship in the
  package. Your own recipes and engines go in `~/.config/hangar`. Added `hangar upgrade` and `hangar --version`.
- Qwen4 on Strata: conversations the RAM cache drops (16 kept there) go to disk instead of being lost, and what is
  on disk survives restarts and swaps (`--conversation-spill-persist`); thinking capped at 16,384 tokens.
- `tests/smoke.py`: checks a live endpoint.

## 0.1.0

First release: recipes, bays, the swapping proxy, `fit`, setup with pinned engines and checksummed files.
