#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/data/longBenchData_Motivation_3round}"
LLAMA_ROOT="${LLAMA_ROOT:-/root/data/llama.cpp/build-cuda}"
MODEL_PATH="${MODEL_PATH:-/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen3.6-27b-fp8}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-EMPTY}"
THINKING_BUDGET="${THINKING_BUDGET:-10000}"
ALLOW_REUSE="${ALLOW_REUSE:-0}"
PID_FILE="${PID_FILE:-${ROOT}/run/compact-only-llama-server.pid}"
LOG_FILE="${LOG_FILE:-${ROOT}/logs/compact-only-llama-server.log}"

mkdir -p "$(dirname "${PID_FILE}")" "$(dirname "${LOG_FILE}")"

if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  if [[ "${ALLOW_REUSE}" == "1" ]]; then
    echo "llama-server is already serving port ${PORT}; reuse explicitly allowed."
    exit 0
  fi
  echo "llama-server is already serving port ${PORT}; stop it before changing THINKING_BUDGET, or set ALLOW_REUSE=1 only when its configuration is known to match." >&2
  exit 2
fi

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "PID ${old_pid} from ${PID_FILE} is still alive; refusing to start another server." >&2
    exit 2
  fi
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="${LLAMA_ROOT}/bin:${LLAMA_ROOT}/lib:${LD_LIBRARY_PATH:-}"

reasoning_args=()
if [[ "${THINKING_BUDGET}" != "none" ]]; then
  if [[ ! "${THINKING_BUDGET}" =~ ^[0-9]+$ ]]; then
    echo "THINKING_BUDGET must be a non-negative integer or 'none', got: ${THINKING_BUDGET}" >&2
    exit 2
  fi
  reasoning_args=(--reasoning-budget "${THINKING_BUDGET}")
fi

nohup "${LLAMA_ROOT}/bin/llama-server" \
  -m "${MODEL_PATH}" \
  -ngl 999 \
  -c 262144 \
  --parallel 1 \
  -b 256 \
  -ub 128 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --api-key "${API_KEY}" \
  --alias "${MODEL_ALIAS}" \
  --spec-type draft-mtp \
  --spec-draft-n-max 4 \
  "${reasoning_args[@]}" \
  >"${LOG_FILE}" 2>&1 &

pid=$!
echo "${pid}" >"${PID_FILE}"
echo "started pid=${pid}; waiting for /v1/models"

for _ in $(seq 1 180); do
  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "llama-server exited before becoming ready; inspect ${LOG_FILE}" >&2
    exit 1
  fi
  if curl -fsS --max-time 3 \
    -H "Authorization: Bearer ${API_KEY}" \
    "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "llama-server ready: model=${MODEL_ALIAS} port=${PORT} thinking_budget=${THINKING_BUDGET}"
    exit 0
  fi
  sleep 2
done

echo "llama-server readiness timed out; inspect ${LOG_FILE}" >&2
exit 1
