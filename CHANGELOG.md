# Changelog

## Unreleased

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
