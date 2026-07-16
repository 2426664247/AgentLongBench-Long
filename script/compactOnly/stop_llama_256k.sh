#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/data/longBenchData_Motivation_3round}"
PID_FILE="${PID_FILE:-${ROOT}/run/compact-only-llama-server.pid}"

if [[ ! -f "${PID_FILE}" ]]; then
  echo "No PID file at ${PID_FILE}; nothing to stop."
  exit 0
fi

pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
if [[ ! "${pid}" =~ ^[0-9]+$ ]] || ! kill -0 "${pid}" 2>/dev/null; then
  rm -f "${PID_FILE}"
  echo "No live server recorded by ${PID_FILE}."
  exit 0
fi

kill "${pid}"
for _ in $(seq 1 30); do
  if ! kill -0 "${pid}" 2>/dev/null; then
    rm -f "${PID_FILE}"
    echo "stopped pid=${pid}"
    exit 0
  fi
  sleep 1
done

echo "pid=${pid} did not exit within 30 seconds; refusing to force kill." >&2
exit 1
