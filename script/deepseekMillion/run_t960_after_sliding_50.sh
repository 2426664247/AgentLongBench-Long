#!/usr/bin/env bash
# Start the DeepSeek-50 Jina T960 experiment only after Sliding validates cleanly.
set -euo pipefail

sliding_finalizer_pid="${1:?usage: $0 SLIDING_FINALIZER_PID [WORK_ROOT]}"
work_root="${2:-/root/blockdata/deepseek_million_qwen_50}"
python_bin="/root/miniconda3/bin/python"
jina_python="$work_root/venvs/jina8k/bin/python"
runner="$work_root/script/deepseekMillion/run_qwen_downstream_t960_50.py"
official_root="/root/blockdata/datasets/AgentLongBench/extracted"
sliding_root="$work_root/deepseek_million_qwen_q8_sliding_window_32k_50"
rag_root="$work_root/deepseek_million_qwen_q8_compact_rag_jina_t960_b32_o8_50"
llama_server="/root/blockdata/llama.cpp/build-cuda/bin/llama-server"
model="/root/blockdata/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf"

mkdir -p "$rag_root/status"

log() {
    printf '%s %s\n' "$(date -Is)" "$*"
}

run() {
    log "runner $*"
    "$python_bin" "$runner" "$@"
}

run_jina() {
    if [[ ! -x "$jina_python" ]]; then
        log "missing Jina virtual environment: $jina_python"
        exit 1
    fi
    log "Jina runner $*"
    env PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$jina_python" "$runner" "$@"
}

while kill -0 "$sliding_finalizer_pid" 2>/dev/null; do
    sleep 30
done

"$python_bin" - "$sliding_root/summary/validation_report.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Sliding validation report is missing: {path}")
report = json.loads(path.read_text(encoding="utf-8"))
required = ("checkpoint_count", "preflight_count", "answer_count", "evaluation_count", "manifest_count")
if report.get("passed") is not True or report.get("expected_count") != 50:
    raise SystemExit(f"Sliding validation did not pass: {report.get('failures')}")
if any(report.get(key) != 50 for key in required):
    raise SystemExit(f"Sliding validation has incomplete coverage: {report}")
if report.get("unresolved_terminal_failures"):
    raise SystemExit("Sliding has unresolved terminal failures")
PY

common=(
    --official-root "$official_root"
    --output-root "$work_root"
    --api-base "http://127.0.0.1:8000/v1"
    --model "qwen3.6-27b-fp8"
    --api-key "EMPTY"
    --attempts 3
)

run verify-inputs "${common[@]}"

mapfile -t qwen_pids < <(pgrep -f "$llama_server")
if [[ ${#qwen_pids[@]} -ne 1 ]]; then
    log "expected exactly one Qwen server, found: ${qwen_pids[*]:-none}"
    exit 1
fi
qwen_pid="${qwen_pids[0]}"
if ! tr '\0' ' ' < "/proc/$qwen_pid/cmdline" | grep -Fq -- "$model"; then
    log "refusing to stop unexpected llama-server PID=$qwen_pid"
    exit 1
fi
log "stopping Qwen PID=$qwen_pid to release the A40 for Jina"
kill -TERM "$qwen_pid"
for _ in $(seq 1 180); do
    if ! kill -0 "$qwen_pid" 2>/dev/null; then
        break
    fi
    sleep 1
done
if kill -0 "$qwen_pid" 2>/dev/null; then
    log "Qwen did not stop within 180 seconds"
    exit 1
fi

log "running Jina T960 GPU retrieval smoke"
run_jina rag-smoke "${common[@]}"
log "preparing all 50 Jina T960 prefix retrieval checkpoints"
run_jina prepare-rag "${common[@]}"

qwen_log="$rag_root/status/qwen_server.log"
log "restarting Qwen with 262144 context, MTP4, and reasoning budget 10000"
nohup "$llama_server" \
    -m "$model" \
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
    > "$qwen_log" 2>&1 < /dev/null &
qwen_pid=$!
printf '%s\n' "$qwen_pid" > "$rag_root/status/qwen_server.pid"
for _ in $(seq 1 240); do
    if curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >/dev/null; then
        break
    fi
    if ! kill -0 "$qwen_pid" 2>/dev/null; then
        log "Qwen exited during startup; inspect $qwen_log"
        exit 1
    fi
    sleep 1
done
if ! curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >/dev/null; then
    log "Qwen did not become ready within 240 seconds"
    exit 1
fi

run preflight-compact-rag "${common[@]}"
run run-compact-rag "${common[@]}" --continue-on-error
run validate-compact-rag "${common[@]}"
run report-compact-rag "${common[@]}"
log "DeepSeek-50 Jina T960 Compact+RAG pipeline completed"
