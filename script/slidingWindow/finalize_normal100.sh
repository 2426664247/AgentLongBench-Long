#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/data/longBenchData_Motivation_3round}"
PY="${PY:-/root/miniconda3/bin/python}"
RUNNER="${RUNNER:-${ROOT}/script/slidingWindow/run_sliding_window.py}"
DATA="${DATA:-${ROOT}/subsets/compact_only_normal100/data/compact_only_normal100.jsonl}"
OUT="${OUT:-${ROOT}/subsets/sliding_window_normal100_qwen32k_totalprompt_budget10k}"
RUN_PID_FILE="${RUN_PID_FILE:-${ROOT}/run/sliding-window-normal100.pid}"
STATUS_FILE="${STATUS_FILE:-${ROOT}/run/sliding-window-normal100-finalizer.status}"

if [[ ! -f "${RUN_PID_FILE}" ]]; then
  echo "Missing runner PID file: ${RUN_PID_FILE}" >&2
  exit 2
fi
run_pid="$(cat "${RUN_PID_FILE}")"
if [[ ! "${run_pid}" =~ ^[0-9]+$ ]]; then
  echo "Invalid runner PID: ${run_pid}" >&2
  exit 2
fi

while kill -0 "${run_pid}" 2>/dev/null; do
  sleep 30
done

set +e
"${PY}" "${RUNNER}" validate --dataset-path "${DATA}" --output-root "${OUT}" \
  >"${ROOT}/logs/sliding-window-normal100-validate.log" 2>&1
validate_status=$?
"${PY}" "${RUNNER}" summarize --dataset-path "${DATA}" --output-root "${OUT}" \
  >"${ROOT}/logs/sliding-window-normal100-summarize.log" 2>&1
summary_status=$?
printf 'validate_status=%s summary_status=%s\n' "${validate_status}" "${summary_status}" >"${STATUS_FILE}"
exit "${summary_status}"
