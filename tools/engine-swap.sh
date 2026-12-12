#!/usr/bin/env bash
# Cycle the qwen4 bay onto the working-tree recipe/engine state, with automatic rollback.
#
# The last COMMITTED state of recipes/ and engines/ is the known-good fallback: engine builds live in
# per-commit directories (an old build is never overwritten), so rolling back is a git checkout plus a restart.
# This script never commits anything; commit the new state yourself once the bench says it is good.
#
#   ROLLBACK_REF=<git ref> [WATCH_S=<seconds>] tools/engine-swap.sh [profile]
#
# ROLLBACK_REF is REQUIRED: the git ref rollback restores when the new config fails (e.g. the commit before the
# config was committed). There is no default, because a bare run would otherwise "roll back" to HEAD, which may
# already contain the config being tried. WATCH_S (default 0, off): after the swap, check the engine's health every
# 30 s for that many seconds and roll back after 2 consecutive failures — catches an engine that dies after this
# script finished (the watchdog alone would restart the NEW config). An intentional `hangar down` during the watch
# also trips it: kill this job when you stop the model on purpose.
#
# Sequence: preflight (the new engine must already be built) -> drain and stop -> setup (build check, downloads,
# prepare) -> start and wait for health -> smoke test through the proxy. Any failure after the stop rolls back:
# git checkout ROLLBACK_REF -- recipes/ engines/, start the old engine, smoke it. Requests that arrive while the engine
# is down are queued by the proxy (streaming ones get SSE heartbeats) or auto-start the model; a request that
# lands mid-setup can get a 503 because prepare markers are mid-refresh — the caller retries.
set -uo pipefail

REPO=/home/pawel/repos/hangar
export HANGAR_HOME=/home/pawel/llm-bench/hangar
export PYTHONPATH=$REPO
MODEL=qwen4-35b-a3b
PROFILE="${1:-}"
ROLLBACK_REF="${ROLLBACK_REF:?set ROLLBACK_REF to the known-good git ref the rollback restores}"
PY=/usr/bin/python3
URL=http://127.0.0.1:18081

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

smoke() {
  "$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL"
}

rollback() {
  log "ROLLBACK: restoring $ROLLBACK_REF config"
  git -C "$REPO" checkout "$ROLLBACK_REF" -- recipes/ engines/ 2>&1 | sed 's/^/  /'
  "$PY" -m hangar down "$MODEL" --now 2>&1 | sed 's/^/  /'
  if "$PY" -m hangar up "$MODEL" ${PROFILE:+$PROFILE} 2>&1 | sed 's/^/  /'; then
    smoke && { log "ROLLBACK OK: known-good engine is up and healthy"; return 0; }
  fi
  log "ROLLBACK FAILED: the known-good engine did not come back — manual attention needed"
  return 1
}

# --- preflight: everything the new state needs must exist BEFORE the old engine is stopped ---
commit=$("$PY" - <<'EOF'
import sys; sys.path.insert(0, "/home/pawel/repos/hangar")
from hangar import config
print(config.recipe("qwen4-35b-a3b").commit)
EOF
) || { log "PREFLIGHT FAIL: recipe does not parse"; exit 1; }
eng_src=/home/pawel/llm-bench/hangar/engines/strata-${commit:0:12}
log "trying $MODEL with strata @ $commit ($eng_src), profile ${PROFILE:-<default>}"
if [ ! -x "$eng_src/build-q4/strata" ] || [ ! -f "$eng_src/.hangar-built" ]; then
  log "PREFLIGHT FAIL: engine not built at $eng_src — run the build first, nothing was stopped"
  exit 1
fi
git -C "$REPO" status --short -- recipes/ engines/ | sed 's/^/  uncommitted: /'

# --- the swap ---
log "stopping $MODEL (drains in-flight requests first)"
"$PY" -m hangar down "$MODEL" 2>&1 | sed 's/^/  /' || { log "down failed"; exit 1; }

log "setup (build check, files, prepare)"
if ! "$PY" -m hangar setup "$MODEL" 2>&1 | sed 's/^/  /'; then
  rollback; exit 1
fi

log "starting $MODEL (health wait up to 900 s)"
if ! "$PY" -m hangar up "$MODEL" ${PROFILE:+$PROFILE} 2>&1 | sed 's/^/  /'; then
  rollback; exit 1
fi

log "smoke test through the proxy"
if ! smoke; then
  rollback; exit 1
fi
log "SWAP OK: $MODEL is up on the new config and healthy"

# Optional post-swap watch (see the header): an engine that dies after this point would otherwise be restarted on
# the NEW config by the watchdog; this restores ROLLBACK_REF instead.
WATCH_S="${WATCH_S:-0}"
if [ "$WATCH_S" -gt 0 ]; then
  log "watching the new engine for ${WATCH_S}s (health every 30 s, rollback after 2 consecutive failures)"
  end=$((SECONDS + WATCH_S))
  fails=0
  while [ "$SECONDS" -lt "$end" ]; do
    sleep 30
    state=$("$PY" - <<'EOF' || echo bad
import sys
sys.path.insert(0, "/home/pawel/repos/hangar")
from hangar import bays
b = bays.bay("qwen4-35b-a3b")
print("ok" if b and b.get("ready") and bays.is_alive(b) and bays.healthy(b, timeout_s=5) else "bad")
EOF
)
    if [ "$state" = "ok" ]; then
      fails=0
    else
      fails=$((fails + 1))
      log "watch: engine not healthy ($fails of 2)"
      if [ "$fails" -ge 2 ]; then
        log "watch: the new engine failed twice; restoring the known-good config"
        rollback
        exit 1
      fi
    fi
  done
  log "watch passed: the new engine stayed healthy for ${WATCH_S}s"
fi
