#!/usr/bin/env bash
# Silex head-to-head: stop the strata bay, serve Silex (1x3090, NVFP4, 64k context / 16 slots), bench it with the
# same protocols (single-stream h2h + concurrent aggregate), then restore the strata bay.
#
# Run only after the NVFP4 download finished (36 verified .ok markers under the model dir). Preflight checks that
# before stopping anything. The strata bay is restored at the end whatever happens to Silex.
#
# Notes for whoever runs it:
#  - Silex loads 26.4G trunk + 20.5G PLE from the HDD: the start can take a few minutes; health is polled up to 900s.
#  - The bench sends chat_template_kwargs {"enable_thinking": false}; if Silex ignores it and thinks anyway, its
#    numbers include reasoning tokens — check ~/llm-bench/ab_silex.log samples before comparing to strata.
set -uo pipefail
REPO=/home/pawel/repos/hangar
export HANGAR_HOME=/home/pawel/llm-bench/hangar PYTHONPATH=$REPO
PY=/usr/bin/python3
MODEL=qwen4-35b-a3b
URL=http://127.0.0.1:18081
SILEX_DIR=/home/pawel/llm-bench/silex
MODELS=/run/media/pawel/data/llm-bench/silex/models
SILEX_URL=http://127.0.0.1:7131
log(){ printf '%s %s\n' "$(date '+%F %T')" "$*"; }

restore_strata() {
  log "restoring the strata bay"
  "$PY" -m hangar up "$MODEL" && "$PY" "$REPO/tests/smoke.py" --url "$URL" --model "$MODEL"
}

M="$MODELS/Qwen4-35B-A3B-NVFP4"
n_part=$(ls "$M"/*.part 2>/dev/null | wc -l)
n_missing=0
for f in "$M"/model-000*-of-00011.safetensors; do
  [ -f "$f.ok" ] || { n_missing=$((n_missing + 1)); log "missing marker: $(basename "$f")"; }
done
for f in config.json hf_quant_config.json generation_config.json model.safetensors.index.json; do
  [ -f "$M/$f.ok" ] || { n_missing=$((n_missing + 1)); log "missing marker: $f"; }
done
log "NVFP4 preflight: $n_part partials, $n_missing missing markers (want 0/0; every byte was verified during the download, 46.92 GB total)"
[ "$n_part" -eq 0 ] && [ "$n_missing" -eq 0 ] || { log "ABORT: download incomplete — nothing was stopped"; exit 1; }
[ -x "$SILEX_DIR/silex/build/silex-1gpu-daemon" ] || { log "ABORT: daemon missing"; exit 1; }

log "stopping the strata bay (drains in-flight requests first)"
"$PY" -m hangar down "$MODEL" || { log "down failed"; exit 1; }

log "starting silex (server.py; daemon under it)"
cd "$SILEX_DIR/silex" || exit 1
"$SILEX_DIR/.venv/bin/python" server/server.py \
  --daemon "$SILEX_DIR/silex/build/silex-1gpu-daemon" \
  --trunk "$MODELS/Qwen4-35B-A3B-NVFP4" \
  --tokenizer "$SILEX_DIR/models/tokenizer.json" \
  --dflash2 "$SILEX_DIR/models/dflash2-q4_0-sel4.pack" \
  --max-seq 65536 --max-slots 16 --gpu-id 0 \
  --model-id silex-nvfp4-1gpu --host 127.0.0.1 --port 7131 \
  > "$SILEX_DIR/server.log" 2>&1 &
SPID=$!
healthy=0
for _ in $(seq 1 180); do
  if curl -sf "$SILEX_URL/health" >/dev/null 2>&1; then healthy=1; break; fi
  kill -0 "$SPID" 2>/dev/null || { log "SILEX DIED during start — see $SILEX_DIR/server.log"; restore_strata; exit 1; }
  sleep 5
done
if [ "$healthy" -ne 1 ]; then
  log "SILEX not healthy after 900s — see $SILEX_DIR/server.log"
  kill "$SPID" 2>/dev/null
  restore_strata
  exit 1
fi
log "silex healthy — warming up (2 throwaway requests; rep0 of a cold engine skews low)"
for _ in 1 2; do
  BENCH_MODEL=silex-nvfp4-1gpu "$PY" - <<'PYWARM' >/dev/null 2>&1 || true
import os, requests
requests.post("http://127.0.0.1:7131/v1/chat/completions",
              json={"model": os.environ["BENCH_MODEL"], "stream": False,
                    "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
                    "max_tokens": 8, "temperature": 0.0}, timeout=300)
PYWARM
done
log "bench running"

BENCH_MODEL=silex-nvfp4-1gpu BENCH_OUT=h2h_silex_results.jsonl REPS=3 \
  "$PY" "$REPO/tools/bench_h2h.py" "$SILEX_URL" 2>&1 | tee ~/llm-bench/ab_silex.log
B=8 BENCH_MODEL=silex-nvfp4-1gpu "$PY" "$REPO/tools/bench_concurrent.py" "$SILEX_URL" 2>&1 | tee -a ~/llm-bench/ab_silex.log
B=16 BENCH_MODEL=silex-nvfp4-1gpu "$PY" "$REPO/tools/bench_concurrent.py" "$SILEX_URL" 2>&1 | tee -a ~/llm-bench/ab_silex.log

log "stopping silex, restoring strata"
kill "$SPID" 2>/dev/null
pkill -f silex-1gpu-daemon 2>/dev/null
sleep 3
restore_strata
log "SILEX TEST DONE — compare ~/llm-bench/ab_silex.log with h2h_qwen4_newpin.jsonl (strata, same protocol)"
