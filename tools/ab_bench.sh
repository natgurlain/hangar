#!/usr/bin/env bash
# Speed A/B: bench the old pin (e17a57f) with the same h2h protocol as the new engine, then restore the new pin.
#
# No setup step on either side: both engine builds exist, the prepare outputs are shared (the tools are identical
# across pins, so the store files are the same bytes), and bays.up checks marker existence, not content.
# Any failure on the old side restores the new pin and restarts it. If this script is killed mid-run, the working
# tree may be left on the old pin: recover with `git checkout HEAD -- recipes/ engines/` and `hangar up qwen4-35b-a3b`.
set -uo pipefail
REPO=/home/pawel/repos/hangar
export HANGAR_HOME=/home/pawel/llm-bench/hangar PYTHONPATH=$REPO
PY=/usr/bin/python3
MODEL=qwen4-35b-a3b
URL=http://127.0.0.1:18081
OLD_REF=e17a57f
log(){ printf '%s %s\n' "$(date '+%F %T')" "$*"; }

restore_new() {
  log "restoring the new pin (HEAD)"
  git -C "$REPO" checkout HEAD -- recipes/ engines/
  "$PY" -m hangar down "$MODEL" --now
  "$PY" -m hangar up "$MODEL" && "$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL"
}

mv ~/llm-bench/h2h_qwen4_results.jsonl ~/llm-bench/h2h_qwen4_newpin.jsonl 2>/dev/null && log "new-engine bench results preserved"

log "flipping to the old pin ($OLD_REF)"
git -C "$REPO" checkout "$OLD_REF" -- recipes/ engines/ || { log "ABORT: checkout old failed"; exit 1; }
grep "^commit" "$REPO/recipes/qwen4-35b-a3b.toml"

log "stopping the new engine, starting the old one"
"$PY" -m hangar down "$MODEL" || { log "ABORT: down failed"; exit 1; }
if ! "$PY" -m hangar up "$MODEL"; then log "UP OLD FAILED"; restore_new; exit 1; fi
if ! "$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL"; then log "SMOKE OLD FAILED"; restore_new; exit 1; fi
log "old engine up and healthy — benching"

REPS=3 "$PY" "$REPO/tools/bench_h2h.py" 2>&1 | tee ~/llm-bench/ab_oldpin.log
mv ~/llm-bench/h2h_qwen4_results.jsonl ~/llm-bench/h2h_qwen4_oldpin.jsonl 2>/dev/null

log "restoring the new pin and verifying"
git -C "$REPO" checkout HEAD -- recipes/ engines/ || { log "WARNING: restore failed — old pin still active"; exit 1; }
"$PY" -m hangar down "$MODEL"
if ! "$PY" -m hangar up "$MODEL"; then log "UP NEW FAILED after restore"; exit 1; fi
"$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL" || { log "SMOKE NEW FAILED"; exit 1; }
log "AB DONE: new engine restored. Results: h2h_qwen4_newpin.jsonl + h2h_qwen4_oldpin.jsonl (12 lines each)"