#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/data/longBenchData_Motivation_3round}"
PID_FILE="${PID_FILE:-${ROOT}/run/sliding-window-llama-server.pid}"
if [[ ! -f "${PID_FILE}" ]]; then
  echo "No PID file at ${PID_FILE}; nothing to stop."
  exit 0
fi
pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
  kill "${pid}"
  for _ in $(seq 1 30); do
    kill -0 "${pid}" 2>/dev/null || break
    sleep 1
  done
fi
rm -f "${PID_FILE}"
echo "Stopped sliding-window llama-server."
