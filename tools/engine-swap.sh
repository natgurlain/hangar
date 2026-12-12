#!/usr/bin/env bash
# Cycle the qwen4 bay onto the working-tree recipe/engine state, with automatic rollback.
#
# The last COMMITTED state of recipes/ and engines/ is the known-good fallback: engine builds live in
# per-commit directories (an old build is never overwritten), so rolling back is a git checkout plus a restart.
# This script never commits anything; commit the new state yourself once the bench says it is good.
#
#   tools/engine-swap.sh [profile]        # default: the recipe's default_profile
#
# Sequence: preflight (the new engine must already be built) -> drain and stop -> setup (build check, downloads,
# prepare) -> start and wait for health -> smoke test through the proxy. Any failure after the stop rolls back:
# git checkout HEAD -- recipes/ engines/, start the old engine, smoke it. Requests that arrive while the engine
# is down are queued by the proxy (streaming ones get SSE heartbeats) or auto-start the model; a request that
# lands mid-setup can get a 503 because prepare markers are mid-refresh — the caller retries.
set -uo pipefail

REPO=/home/pawel/repos/hangar
export HANGAR_HOME=/home/pawel/llm-bench/hangar
export PYTHONPATH=$REPO
MODEL=qwen4-35b-a3b
PROFILE="${1:-}"
ROLLBACK_REF="${ROLLBACK_REF:-HEAD}"   # the git ref rollback restores when the new config fails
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
