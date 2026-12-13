#!/usr/bin/env bash
# Hangar remote bay runner for Google Colab G4 (RTX PRO 6000 Blackwell, 96 GB VRAM, 176 GiB RAM).
#
# Runs in the foreground as a Hangar bay process:
#   1. Allocates (or reuses) a Colab G4 session via `google-colab-cli`.
#   2. Provisions & starts the inference server on remote 127.0.0.1:8090:
#        - --mode vllm-qwen4 : vLLM serving Qwen4-35B-A3B (FP8 / NVFP4) at 512K+ for parallel agents
#        - --mode maya-glm53 : Project Maya (sm_120) serving GLM-5.3-Flash-Uncensored EXL3 + DFlash2
#   3. Starts a remote dead-man's switch watchdog inside the Colab VM (stops the VM if silent for
#      --remote-idle-min minutes, even if the local host reboots or loses connectivity).
#   4. Holds a self-healing SSH port-forward: 127.0.0.1:<port> -> Colab:8090.
#   5. On SIGTERM / SIGINT (`hangar down` or Hangar's local idle watchdog), kills the tunnel and
#      runs `colab stop -s <session>` to immediately end Colab Compute Unit billing.
set -euo pipefail

NAME=""
PORT=""
CTX="131072"
RUN_DIR=""
MODE=""
SESSION=""
TIER="3.05"
HF_REPO=""
KV_DTYPE="nvfp4"
INDEXER_KV_DTYPE="fp8"
QUANTIZATION=""
GPU_MEM_UTIL="0.92"
REMOTE_PORT="8090"
REMOTE_IDLE_MIN="${COLAB_REMOTE_IDLE_MIN:-45}"
WAIT_FOR_GPU="1"

while [ $# -gt 0 ]; do
  case "$1" in
    --name)             NAME="$2"; shift 2 ;;
    --port)             PORT="$2"; shift 2 ;;
    --ctx)              CTX="$2"; shift 2 ;;
    --run-dir)          RUN_DIR="$2"; shift 2 ;;
    --mode)             MODE="$2"; shift 2 ;;
    --session|-s)       SESSION="$2"; shift 2 ;;
    --tier)             TIER="$2"; shift 2 ;;
    --hf-repo)          HF_REPO="$2"; shift 2 ;;
    --kv-dtype)         KV_DTYPE="$2"; shift 2 ;;
    --indexer-kv-dtype) INDEXER_KV_DTYPE="$2"; shift 2 ;;
    --quantization)     QUANTIZATION="$2"; shift 2 ;;
    --gpu-mem-util)     GPU_MEM_UTIL="$2"; shift 2 ;;
    --remote-idle-min)  REMOTE_IDLE_MIN="$2"; shift 2 ;;
    --no-wait)          WAIT_FOR_GPU="0"; shift ;;
    *)                  echo "[colab-g4] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[ -n "$NAME" ] || { echo "[colab-g4] Missing --name" >&2; exit 2; }
[ -n "$PORT" ] || { echo "[colab-g4] Missing --port" >&2; exit 2; }
[ -n "$MODE" ] || { echo "[colab-g4] Missing --mode (vllm-qwen4 | maya-glm53)" >&2; exit 2; }
[ -n "$SESSION" ] || SESSION="$NAME"

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
if [ ! -x "$COLAB_BIN" ]; then
  COLAB_BIN="$(command -v colab 2>/dev/null || true)"
fi
if [ -z "$COLAB_BIN" ] || [ ! -x "$COLAB_BIN" ]; then
  echo "[colab-g4] Error: colab CLI not found. Install google-colab-cli or set COLAB_BIN." >&2
  exit 1
fi

COLAB_AUTH="${COLAB_AUTH:-}"
COLAB_ARGS=()
if [ -n "$COLAB_AUTH" ]; then
  COLAB_ARGS=(--auth "$COLAB_AUTH")
fi

run_colab() {
  "$COLAB_BIN" "${COLAB_ARGS[@]}" "$@"
}

proxy_cmd_str() {
  if [ -n "$COLAB_AUTH" ]; then
    printf '%s --auth %s ssh --proxy-mode -s %s -i %s' "$COLAB_BIN" "$COLAB_AUTH" "$SESSION" "$KEY"
  else
    printf '%s ssh --proxy-mode -s %s -i %s' "$COLAB_BIN" "$SESSION" "$KEY"
  fi
}

KEY="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
if [ ! -f "$KEY" ]; then
  echo "[colab-g4] Generating ed25519 SSH key at $KEY ..."
  mkdir -p "$(dirname "$KEY")"
  ssh-keygen -t ed25519 -N "" -C "colab-cli" -f "$KEY" >/dev/null
fi

SSH_PID=""
REMOTE_SCRIPT_FILE=""
STOPPED=0

cleanup_and_stop() {
  [ "$STOPPED" -eq 1 ] && return 0
  STOPPED=1
  echo "[colab-g4] Shutting down bay '$NAME' (session '$SESSION')..."
  if [ -n "$SSH_PID" ] && kill -0 "$SSH_PID" 2>/dev/null; then
    kill "$SSH_PID" 2>/dev/null || true
    wait "$SSH_PID" 2>/dev/null || true
  fi
  [ -n "$REMOTE_SCRIPT_FILE" ] && rm -f "$REMOTE_SCRIPT_FILE" || true
  echo "[colab-g4] Stopping billable Colab session '$SESSION'..."
  run_colab stop -s "$SESSION" || true
  run_colab usage || true
  echo "[colab-g4] Stopped."
  exit 0
}

trap cleanup_and_stop TERM INT

create_g4_session() {
  local attempt=1
  local base_delays=(30 45 60 90 120)
  local max_cap="${COLAB_WAIT_CAP:-120}"
  local max_attempts="${COLAB_MAX_ATTEMPTS:-0}"

  echo "[colab-g4] Creating Colab G4 session '$SESSION' (~10.05 CU/hr)..."
  while true; do
    local out rc=0
    # Never pass --high-mem for G4; G4 already allocates the 176 GiB RAM / 48 vCPU shape.
    out="$(COLAB_CLI_ASSIGN_RETRIES=0 run_colab new -s "$SESSION" --gpu G4 2>&1)" || rc=$?
    if [ "$rc" -eq 0 ] && ! grep -qiE "Error:|Traceback|Service Unavailable|Allocation refused|Backend rejected" <<<"$out"; then
      echo "[colab-g4] Session '$SESSION' allocated (attempt #$attempt)."
      return 0
    fi

    local clean_err
    clean_err="$(printf '%s\n' "$out" | sed -E '/^[╭│╰]/d' | tr '\n' ' ' | tr -s ' ')"

    # Hard stops: quota, too many sessions (412), rate-limit (429), auth (401/403), invalid tier (400).
    if grep -qiE "Allocation refused|precondition failed|Backend rejected|TooManyAssignmentsError|Too Many Requests|Unauthorized|Forbidden|not entitled|no quota|insufficient|invalid_grant|token.*expired|No valid default credentials|HTTP[^0-9]*(401|403|429)" <<<"$clean_err"; then
      echo "[colab-g4] Hard stop from Colab (not retrying):" >&2
      printf '%s\n' "$out" >&2
      return 1
    fi

    if [ "$WAIT_FOR_GPU" = "1" ] && grep -qiE "Service[[:space:]]*Unavailable|503|502|504|ReadTimeout|timed out|Temporary|capacity|Resource[[:space:]]*Exhausted" <<<"$clean_err"; then
      if [ "$max_attempts" -gt 0 ] && [ "$attempt" -ge "$max_attempts" ]; then
        echo "[colab-g4] Reached COLAB_MAX_ATTEMPTS=$max_attempts without available G4." >&2
        return 1
      fi
      local idx=$((attempt - 1))
      [ "$idx" -ge "${#base_delays[@]}" ] && idx=$((${#base_delays[@]} - 1))
      local delay="${base_delays[$idx]}"
      [ "$delay" -gt "$max_cap" ] && delay="$max_cap"
      echo "[colab-g4] G4 busy (503). Waiting ${delay}s before retry #$((attempt + 1))..."
      sleep "$delay"
      attempt=$((attempt + 1))
      continue
    fi

    echo "[colab-g4] Failed to create Colab G4 session:" >&2
    printf '%s\n' "$out" >&2
    return 1
  done
}

# Allocate G4 session if not already active
session_rc=0
session_check="$(run_colab status -s "$SESSION" 2>&1)" || session_rc=$?
if [ "$session_rc" -ne 0 ] || grep -qiE "not found|no active sessions|does not exist" <<<"$session_check"; then
  create_g4_session
else
  echo "[colab-g4] Reusing active Colab session '$SESSION'."
fi
run_colab usage || true

REMOTE_SCRIPT_FILE="$(mktemp)"

# Common remote dead-man's switch snippet appended inside remote provisioning scripts:
# Monitors /content/server.log mtime; if silent for REMOTE_IDLE_MIN minutes (e.g. local host
# died/rebooted and even Hangar's 30s health checks stopped arriving), terminates the server
# and exits the Colab runtime so it cannot burn CU overnight.
write_remote_maya_script() {
  local hf_repo model_dir spec_min_p
  case "$TIER" in
    2.51)
      hf_repo="MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3"
      model_dir="MikeRoz-2.51bpw-uncensored"
      spec_min_p="0.95"
      ;;
    3.05)
      hf_repo="MikeRoz/GLM-5.3-Flash-Uncensored-3.05bpw-h6-exl3"
      model_dir="MikeRoz-3.05bpw-uncensored"
      spec_min_p="0.90"
      ;;
    4.05)
      hf_repo="MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3"
      model_dir="MikeRoz-4.05bpw-uncensored"
      spec_min_p="0.95"
      ;;
    *)
      echo "[colab-g4] Unsupported maya-glm53 tier '$TIER' (use 2.51, 3.05, or 4.05)" >&2
      exit 2
      ;;
  esac
  REMOTE_ARGS=("$hf_repo" "$model_dir" "$CTX" "$spec_min_p" "$NAME" "$REMOTE_PORT" "$REMOTE_IDLE_MIN")

  cat > "$REMOTE_SCRIPT_FILE" <<'REMOTE_EOF'
set -euo pipefail
HF_REPO="$1"
MODEL_DIR="$2"
CTX="$3"
SPEC_MIN_P="$4"
MODEL_NAME="$5"
REMOTE_PORT="$6"
REMOTE_IDLE_MIN="$7"

export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

echo "[remote] [1/6] Checking tools & Python dependencies..."
if ! command -v ninja >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
  apt-get -qq update
  apt-get -qq install -y aria2 ninja-build cmake build-essential
fi
if ! python3 -c "import huggingface_hub, jinja2, regex, yaml, tqdm, requests, PIL, psutil, jsonschema" 2>/dev/null; then
  pip -q install -U huggingface_hub jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5"
fi

echo "[remote] [2/6] Building Project Maya (CUDA sm_120)..."
cd /content
if [ ! -f /content/project-maya/CMakeLists.txt ]; then
  rm -rf /content/project-maya
  git clone --depth 1 https://github.com/mw00/project-maya.git /content/project-maya
fi
cd /content/project-maya
if [ ! -x /content/project-maya/build/maya ]; then
  python3 -c 'import setup as S; S.get_llama_cpp()'
  cmake -G Ninja -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DSTRATA_NATIVE_EXPERTS=ON \
    -DSTRATA_BUILD_TESTS=OFF \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCUDAToolkit_ROOT=/usr/local/cuda \
    -DSTRATA_GGML_DIR=/content/project-maya/third_party/llama.cpp
  cmake --build build --target maya -j 24
fi

echo "[remote] [3/6] Downloading DFlash2 drafter & ${HF_REPO}..."
mkdir -p /content/models/dflash2 "/content/models/${MODEL_DIR}"
if [ ! -f /content/models/dflash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf ]; then
  tmp="/content/models/dflash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf.tmp"
  rm -f "$tmp"
  curl -fSL -o "$tmp" \
    "https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF/resolve/f3569acb7f9cee95e66d24442d75536eb00ab842/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf"
  mv -f "$tmp" /content/models/dflash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf
fi
if [ ! -f "/content/models/${MODEL_DIR}/pack/.packed_ok" ]; then
  for d in /content/models/MikeRoz-*; do
    [ -d "$d" ] && [ "$(basename "$d")" != "$MODEL_DIR" ] && rm -rf "$d"
  done
  HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1 python3 - "$HF_REPO" "/content/models/${MODEL_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8)
PY
fi

echo "[remote] [4/6] Packing EXL3 weights (zero-copy)..."
if [ ! -f "/content/models/${MODEL_DIR}/pack/.packed_ok" ]; then
  rm -rf "/content/models/${MODEL_DIR}/pack"
  python3 /content/project-maya/tools/exl3_pack.py --model "/content/models/${MODEL_DIR}"
  touch "/content/models/${MODEL_DIR}/pack/.packed_ok"
fi

echo "[remote] [5/6] Writing Maya server config..."
python3 - "$MODEL_DIR" "$CTX" "$SPEC_MIN_P" "$MODEL_NAME" "$REMOTE_PORT" <<'PY'
import json, sys
model_dir, ctx, spec_p, model_name, port = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
pack = f"/content/models/{model_dir}/pack"
args = [
    "--glm-pack", pack,
    "--max-context", str(ctx),
    "--vram-reserve-mib", "200",
    "--glm-ram-resident",
    "--dflash", "/content/models/dflash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf",
    "--spec-min-p", spec_p,
]
if ctx <= 131072:
    args += ["--kv", "k8v4"]
else:
    args += ["--kv", "int8", "--kv-resident", "20480"]
cfg = {
    "exe": "/content/project-maya/build/maya",
    "pack": pack,
    "tokenizer": f"{pack}/tokenizer",
    "model": model_name,
    "model_name": model_name,
    "host": "127.0.0.1",
    "port": port,
    "max_context": ctx,
    "args": args,
    "env": {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0",
        "MAYA_GLM_PCIE_SHARE": "0.00",
        "MAYA_GLM_CPU_LANE": "18",
        "MAYA_GLM_NGRAM_DRAFT": "1",
        "MAYA_GLM_DSA_GRAPHS": "1",
    },
}
with open("/content/maya-glm53.json", "w") as f:
    json.dump(cfg, f, indent=2)
PY

echo "[remote] [6/6] Starting Project Maya server on 127.0.0.1:${REMOTE_PORT}..."
pkill -f "serve/server.py" 2>/dev/null || true
pkill -f "build/maya" 2>/dev/null || true
pkill -f "colab-idle-watchdog.sh" 2>/dev/null || true
sleep 1

nohup python3 /content/project-maya/serve/server.py \
  --engine maya \
  --config /content/maya-glm53.json \
  --host 127.0.0.1 \
  --port "$REMOTE_PORT" \
  > /content/server.log 2>&1 < /dev/null &
srv_pid=$!

ready=0
for i in $(seq 1 270); do
  if ! kill -0 "$srv_pid" 2>/dev/null; then
    echo "[remote] Maya server exited during load. Last 40 lines:" >&2
    tail -n 40 /content/server.log >&2 || true
    exit 42
  fi
  if curl -sf "http://127.0.0.1:${REMOTE_PORT}/v1/models" >/dev/null 2>&1; then
    ready=1
    break
  fi
  [ $((i % 15)) -eq 0 ] && echo "[remote] still loading Maya (${i}x2s)..."
  sleep 2
done
if [ "$ready" -ne 1 ]; then
  echo "[remote] Maya server did not become ready within 540s." >&2
  tail -n 40 /content/server.log >&2 || true
  exit 42
fi

# Start remote dead-man's switch watchdog
if [ "${REMOTE_IDLE_MIN:-0}" -gt 0 ]; then
  cat > /content/colab-idle-watchdog.sh <<'WD_EOF'
#!/usr/bin/env bash
IDLE_LIMIT_S=$(( ${1:-45} * 60 ))
LOGFILE="/content/server.log"
while true; do
  sleep 60
  [ -f "$LOGFILE" ] || continue
  now="$(date +%s)"
  mtime="$(stat -c %Y "$LOGFILE" 2>/dev/null || echo "$now")"
  idle=$((now - mtime))
  if [ "$idle" -ge "$IDLE_LIMIT_S" ]; then
    echo "[watchdog] No activity for ${idle}s (>= ${IDLE_LIMIT_S}s); shutting down runtime." >> "$LOGFILE"
    pkill -f "serve/server.py" 2>/dev/null || true
    pkill -f "build/maya" 2>/dev/null || true
    kill -TERM 1 2>/dev/null || true
    exit 0
  fi
done
WD_EOF
  chmod +x /content/colab-idle-watchdog.sh
  nohup /content/colab-idle-watchdog.sh "$REMOTE_IDLE_MIN" >/dev/null 2>&1 < /dev/null &
fi
echo "[remote] Maya server ready (dead-man watchdog: ${REMOTE_IDLE_MIN}m)."
REMOTE_EOF
}

write_remote_vllm_script() {
  [ -n "$HF_REPO" ] || HF_REPO="Qwen/Qwen4-35B-A3B-FP8"
  REMOTE_ARGS=("$HF_REPO" "$CTX" "$NAME" "$REMOTE_PORT" "$KV_DTYPE" "$INDEXER_KV_DTYPE" "$QUANTIZATION" "$GPU_MEM_UTIL" "$REMOTE_IDLE_MIN")

  cat > "$REMOTE_SCRIPT_FILE" <<'REMOTE_EOF'
set -euo pipefail
HF_REPO="$1"
CTX="$2"
MODEL_NAME="$3"
REMOTE_PORT="$4"
KV_DTYPE="$5"
INDEXER_KV_DTYPE="$6"
QUANTIZATION="$7"
GPU_MEM_UTIL="$8"
REMOTE_IDLE_MIN="$9"

export PATH="/usr/local/cuda/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "[remote] [1/3] Ensuring uv and vLLM environment..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x /content/vllm-venv/bin/vllm ]; then
  uv venv /content/vllm-venv --python 3.12
  uv pip install --python /content/vllm-venv/bin/python -U vllm hf_transfer huggingface_hub
fi

echo "[remote] [2/3] Launching vLLM for ${HF_REPO} (ctx=${CTX}, kv=${KV_DTYPE})..."
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "colab-idle-watchdog.sh" 2>/dev/null || true
sleep 2

VLLM_ARGS=(
  serve "$HF_REPO"
  --served-model-name "$MODEL_NAME"
  --trust-remote-code
  --max-model-len "$CTX"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --enable-prefix-caching
  --host 127.0.0.1
  --port "$REMOTE_PORT"
)
if [ -n "$KV_DTYPE" ] && [ "$KV_DTYPE" != "auto" ]; then
  VLLM_ARGS+=(--kv-cache-dtype "$KV_DTYPE")
fi
if [ -n "$INDEXER_KV_DTYPE" ] && [ "$INDEXER_KV_DTYPE" != "none" ]; then
  VLLM_ARGS+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
fi
if [ -n "$QUANTIZATION" ]; then
  VLLM_ARGS+=(--quantization "$QUANTIZATION")
fi

nohup /content/vllm-venv/bin/vllm "${VLLM_ARGS[@]}" > /content/server.log 2>&1 < /dev/null &
srv_pid=$!

echo "[remote] [3/3] Waiting for vLLM to download & load ${HF_REPO}..."
ready=0
for i in $(seq 1 450); do
  if ! kill -0 "$srv_pid" 2>/dev/null; then
    echo "[remote] vLLM exited during startup. Last 50 lines:" >&2
    tail -n 50 /content/server.log >&2 || true
    exit 42
  fi
  if curl -sf "http://127.0.0.1:${REMOTE_PORT}/v1/models" >/dev/null 2>&1; then
    ready=1
    break
  fi
  [ $((i % 15)) -eq 0 ] && echo "[remote] still starting vLLM (${i}x2s)..."
  sleep 2
done
if [ "$ready" -ne 1 ]; then
  echo "[remote] vLLM did not become ready within 900s." >&2
  tail -n 50 /content/server.log >&2 || true
  exit 42
fi

if [ "${REMOTE_IDLE_MIN:-0}" -gt 0 ]; then
  cat > /content/colab-idle-watchdog.sh <<'WD_EOF'
#!/usr/bin/env bash
IDLE_LIMIT_S=$(( ${1:-45} * 60 ))
LOGFILE="/content/server.log"
while true; do
  sleep 60
  [ -f "$LOGFILE" ] || continue
  now="$(date +%s)"
  mtime="$(stat -c %Y "$LOGFILE" 2>/dev/null || echo "$now")"
  idle=$((now - mtime))
  if [ "$idle" -ge "$IDLE_LIMIT_S" ]; then
    echo "[watchdog] No activity for ${idle}s (>= ${IDLE_LIMIT_S}s); shutting down runtime." >> "$LOGFILE"
    pkill -f "vllm serve" 2>/dev/null || true
    kill -TERM 1 2>/dev/null || true
    exit 0
  fi
done
WD_EOF
  chmod +x /content/colab-idle-watchdog.sh
  nohup /content/colab-idle-watchdog.sh "$REMOTE_IDLE_MIN" >/dev/null 2>&1 < /dev/null &
fi
echo "[remote] vLLM ready on :${REMOTE_PORT} (dead-man watchdog: ${REMOTE_IDLE_MIN}m)."
REMOTE_EOF
}

case "$MODE" in
  maya-glm53) write_remote_maya_script ;;
  vllm-qwen4) write_remote_vllm_script ;;
  *) echo "[colab-g4] Unknown --mode '$MODE' (expected vllm-qwen4 or maya-glm53)" >&2; exit 2 ;;
esac

run_remote_provision() {
  local max_tries=4 try=1
  local pcmd
  pcmd="$(proxy_cmd_str)"
  while [ "$try" -le "$max_tries" ]; do
    local rc=0
    ssh -i "$KEY" \
      -o "ProxyCommand=${pcmd}" \
      -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null \
      -o ServerAliveInterval=20 \
      -o ServerAliveCountMax=6 \
      -o ConnectTimeout=25 \
      root@colab \
      "bash -s -- $(printf '%q ' "${REMOTE_ARGS[@]}")" \
      < "$REMOTE_SCRIPT_FILE" || rc=$?
    [ "$rc" -eq 0 ] && return 0
    if [ "$rc" -eq 42 ] || [ "$rc" -eq 130 ]; then
      return "$rc"
    fi
    if [ "$try" -lt "$max_tries" ]; then
      local wait_s=$((try * 5))
      echo "[colab-g4] Provision SSH interrupted (rc=$rc); retrying ($try/$max_tries) in ${wait_s}s..." >&2
      sleep "$wait_s"
    fi
    try=$((try + 1))
  done
  echo "[colab-g4] Remote provisioning failed after $max_tries attempts." >&2
  return 1
}

if ! run_remote_provision; then
  echo "[colab-g4] Provisioning failed; stopping Colab session '$SESSION' to prevent billing leak..." >&2
  cleanup_and_stop
  exit 1
fi
rm -f "$REMOTE_SCRIPT_FILE"
REMOTE_SCRIPT_FILE=""

echo "[colab-g4] Remote server ready; opening self-healing SSH tunnel 127.0.0.1:${PORT} -> Colab:${REMOTE_PORT}..."
PCMD="$(proxy_cmd_str)"
while true; do
  ssh -N \
    -L "127.0.0.1:${PORT}:127.0.0.1:${REMOTE_PORT}" \
    -i "$KEY" \
    -o "ProxyCommand=${PCMD}" \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=20 \
    -o ServerAliveCountMax=3 \
    -o ConnectTimeout=20 \
    root@colab < /dev/null &
  SSH_PID=$!
  wait "$SSH_PID" || true
  SSH_PID=""
  [ "$STOPPED" -eq 1 ] && exit 0
  echo "[colab-g4] SSH tunnel disconnected at $(date '+%H:%M:%S'); reconnecting in 3s..."
  sleep 3
done
