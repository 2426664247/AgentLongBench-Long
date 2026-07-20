#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/data/longBenchData_Motivation_3round}"
LLAMA_ROOT="${LLAMA_ROOT:-/root/data/llama.cpp/build-cuda}"
MODEL_PATH="${MODEL_PATH:-/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen3.6-27b-fp8}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-EMPTY}"
THINKING_BUDGET="${THINKING_BUDGET:-10000}"
PID_FILE="${PID_FILE:-${ROOT}/run/sliding-window-llama-server.pid}"
LOG_FILE="${LOG_FILE:-${ROOT}/logs/sliding-window-llama-server.log}"

mkdir -p "$(dirname "${PID_FILE}")" "$(dirname "${LOG_FILE}")"
if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "llama-server is already serving port ${PORT}; refusing to reuse an unknown configuration." >&2
  exit 2
fi
if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}" 2>/dev/null || true)" 2>/dev/null; then
  echo "PID from ${PID_FILE} is still alive; refusing to start another server." >&2
  exit 2
fi
if [[ ! "${THINKING_BUDGET}" =~ ^[0-9]+$ ]]; then
  echo "THINKING_BUDGET must be a non-negative integer, got: ${THINKING_BUDGET}" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="${LLAMA_ROOT}/bin:${LLAMA_ROOT}/lib:${LD_LIBRARY_PATH:-}"
nohup "${LLAMA_ROOT}/bin/llama-server" \
  -m "${MODEL_PATH}" -ngl 999 -c 262144 --parallel 1 -b 256 -ub 128 \
  --host 127.0.0.1 --port "${PORT}" --api-key "${API_KEY}" --alias "${MODEL_ALIAS}" \
  --spec-type draft-mtp --spec-draft-n-max 4 --reasoning-budget "${THINKING_BUDGET}" \
  >"${LOG_FILE}" 2>&1 &
pid=$!
echo "${pid}" >"${PID_FILE}"
for _ in $(seq 1 180); do
  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "llama-server exited before readiness; inspect ${LOG_FILE}" >&2
    exit 1
  fi
  if curl -fsS --max-time 3 -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "llama-server ready: model=${MODEL_ALIAS} port=${PORT} thinking_budget=${THINKING_BUDGET}"
    exit 0
  fi
  sleep 2
done
echo "llama-server readiness timed out; inspect ${LOG_FILE}" >&2
exit 1
