#!/usr/bin/env bash
# Continue the DeepSeek-50 downstream run after an already-started CompactOnly PID.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <compact-only-pid>" >&2
  exit 2
fi

COMPACT_ONLY_PID="$1"
WORK_ROOT="/root/blockdata/deepseek_million_qwen_50"
PY="/root/miniconda3/bin/python"
PY_JINA="$WORK_ROOT/venvs/jina8k/bin/python"
RUNNER="$WORK_ROOT/script/deepseekMillion/run_qwen_downstream_50.py"
OFFICIAL_ROOT="/root/blockdata/datasets/AgentLongBench/extracted"
LLAMA_SERVER="/root/blockdata/llama.cpp/build-cuda/bin/llama-server"
MODEL="/root/blockdata/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf"
QWEN_PID="${QWEN_PID:-7017}"
COMPACT_ONLY_ROOT="$WORK_ROOT/deepseek_million_qwen_q8_compact_only_50"
RAG_ROOT="$WORK_ROOT/deepseek_million_qwen_q8_compact_rag_jina_t30_b1024_o128_50"
STATUS_ROOT="$WORK_ROOT/status"
mkdir -p "$STATUS_ROOT" "$RAG_ROOT/status"

COMMON=(
  --official-root "$OFFICIAL_ROOT"
  --output-root "$WORK_ROOT"
  --api-base "http://127.0.0.1:8000/v1"
  --model "qwen3.6-27b-fp8"
  --api-key "EMPTY"
  --attempts 3
)

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

run() {
  log "runner $*"
  "$PY" "$RUNNER" "$@"
}

run_jina() {
  if [[ ! -x "$PY_JINA" ]]; then
    log "missing Jina virtual environment: $PY_JINA"
    exit 1
  fi
  log "Jina runner $*"
  env PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY_JINA" "$RUNNER" "$@"
}

wait_for_compact_only() {
  log "waiting for CompactOnly PID=$COMPACT_ONLY_PID"
  while kill -0 "$COMPACT_ONLY_PID" 2>/dev/null; do
    sleep 30
  done
}

stop_qwen() {
  if ! kill -0 "$QWEN_PID" 2>/dev/null; then
    log "Qwen PID=$QWEN_PID is already stopped"
    return
  fi
  if ! tr '\0' ' ' < "/proc/$QWEN_PID/cmdline" | grep -Fq -- "$MODEL"; then
    log "refusing to stop unexpected PID=$QWEN_PID"
    exit 1
  fi
  log "stopping Qwen PID=$QWEN_PID"
  kill "$QWEN_PID"
  for _ in $(seq 1 180); do
    if ! kill -0 "$QWEN_PID" 2>/dev/null; then
      log "Qwen stopped"
      return
    fi
    sleep 1
  done
  log "Qwen did not exit within 180 seconds"
  exit 1
}

start_qwen() {
  local log_path="$RAG_ROOT/status/qwen_server.log"
  log "starting Qwen with 262144 context, MTP4, reasoning budget 10000"
  nohup "$LLAMA_SERVER" \
    -m "$MODEL" \
    -ngl 999 \
    -c 262144 \
    --parallel 1 \
    -b 256 \
    -ub 128 \
    --host 127.0.0.1 \
    --port 8000 \
    --api-key EMPTY \
    --alias qwen3.6-27b-fp8 \
    --spec-type draft-mtp \
    --spec-draft-n-max 4 \
    --reasoning-budget 10000 \
    > "$log_path" 2>&1 < /dev/null &
  QWEN_PID=$!
  printf '%s\n' "$QWEN_PID" > "$RAG_ROOT/status/qwen_server.pid"
  for _ in $(seq 1 240); do
    if curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >/dev/null; then
      log "Qwen ready PID=$QWEN_PID"
      return
    fi
    if ! kill -0 "$QWEN_PID" 2>/dev/null; then
      log "Qwen exited during startup; inspect $log_path"
      exit 1
    fi
    sleep 1
  done
  log "Qwen did not become ready within 240 seconds"
  exit 1
}

wait_for_compact_only
run validate-compact-only "${COMMON[@]}"
stop_qwen
log "starting Jina GPU fixed-sample smoke"
run_jina rag-smoke "${COMMON[@]}"
log "preparing all 50 prefix-only T30 retrieval checkpoints"
run_jina prepare-rag "${COMMON[@]}"
start_qwen
run preflight-compact-rag "${COMMON[@]}"
run run-compact-rag "${COMMON[@]}" --continue-on-error
run validate-compact-rag "${COMMON[@]}"
run report "${COMMON[@]}"
log "DeepSeek-50 Qwen downstream pipeline completed"
