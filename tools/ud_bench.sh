#!/usr/bin/env bash
# Measure the UD-IQ4_XS variant against the live IQ3_XXS baseline (same engine pin, same h2h protocol,
# corrected prompts), then restore the IQ3_XXS recipe + engine.
#
# Two UD windows:
#   1. UD@256k — the variant default, every expert in VRAM (24.0 GB measured; fills the card).
#   2. UD@512k — default_profile flipped; --expert-cache auto spills experts off the GPU (recipe says ~half speed).
#      If this window fails to start, that itself is the answer for 512k-on-UD; IQ3_XXS is restored either way.
#
# Baseline to compare against (IQ3_XXS@512k, same protocol, ~/llm-bench/h2h_qwen4_results.jsonl):
#   new_code 365.1 / edit_doc 748.8 / copy_code 929.2 / prose 217.3 tok/s
# Any failure restores IQ3_XXS immediately (recipe checkout + engine restart + smoke).
set -uo pipefail
REPO=/home/pawel/repos/hangar
export HANGAR_HOME=/home/pawel/llm-bench/hangar PYTHONPATH=$REPO
PY=/usr/bin/python3
MODEL=qwen4-35b-a3b
URL=http://127.0.0.1:18081
VARIANT=$REPO/tools/variants/qwen4-35b-a3b-iq4xs.toml
RECIPE=$REPO/recipes/qwen4-35b-a3b.toml
STORE=$HANGAR_HOME/models/qwen4-35b-a3b/strata
log(){ printf '%s %s\n' "$(date '+%F %T')" "$*"; }

restore_iq3() {
  log "restoring the IQ3_XXS recipe + engine"
  git -C "$REPO" checkout HEAD -- recipes/qwen4-35b-a3b.toml
  "$PY" -m hangar down "$MODEL" --now
  if "$PY" -m hangar up "$MODEL" && "$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL"; then
    log "IQ3_XXS restored and healthy"
  else
    log "RESTORE FAILED — IQ3_XXS engine is not up; investigate with: hangar status / engine logs"
  fi
}

for f in "$STORE/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf" "$STORE/pack-trunk40" "$STORE/expert-profile-40x256.bin"; do
  [ -e "$f" ] && [ -e "$f.ok" ] || { log "ABORT: missing $(basename "$f") or its marker"; exit 1; }
done
log "preflight ok: UD trunk40 + pack + expert profile present with markers"

cp "$VARIANT" "$RECIPE" || { log "ABORT: recipe copy failed"; exit 1; }
log "recipe -> UD-IQ4_XS (default profile 256k)"

run_window() {  # $1 profile label, $2 results file, $3 log file
  log "UD@$1: stopping the current engine, starting UD"
  "$PY" -m hangar down "$MODEL" || { log "down failed"; return 1; }
  "$PY" -m hangar up "$MODEL" || { log "UP UD@$1 FAILED"; return 1; }
  "$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL" || { log "SMOKE UD@$1 FAILED"; return 1; }
  log "UD@$1 up — benching (REPS=3)"
  REPS=3 BENCH_OUT="$2" "$PY" "$REPO/tools/bench_h2h.py" 2>&1 | tee ~/llm-bench/"$3"
}

if run_window "256k" h2h_ud256k_results.jsonl ab_ud256k.log; then
  log "UD@256k window done"
else
  log "UD@256k window FAILED"
  restore_iq3
  exit 1
fi

sed -i 's/^default_profile = "256k"/default_profile = "512k"/' "$RECIPE"
log "recipe default_profile -> 512k (expert-cache auto, spills)"
if run_window "512k" h2h_ud512k_results.jsonl ab_ud512k.log; then
  log "UD@512k window done"
else
  log "UD@512k window FAILED (expert-cache auto at 512k may not start — that is itself the answer)"
  restore_iq3
  exit 1
fi

restore_iq3
log "UD BENCH DONE: compare ~/llm-bench/ab_ud256k.log + ab_ud512k.log against the IQ3_XXS baseline"