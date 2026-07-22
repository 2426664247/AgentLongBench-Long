#!/usr/bin/env bash
# Run strict post-processing after a detached Sliding Window batch exits.
set -euo pipefail

run_pid="${1:?usage: $0 RUN_PID [WORK_ROOT]}"
work_root="${2:-/root/blockdata/deepseek_million_qwen_50}"
python_bin="/root/miniconda3/bin/python"
runner="$work_root/script/deepseekMillion/run_qwen_sliding_window_32k_50.py"
official_root="/root/blockdata/datasets/AgentLongBench/extracted"
output_root="$work_root/deepseek_million_qwen_q8_sliding_window_32k_50"

while kill -0 "$run_pid" 2>/dev/null; do
    sleep 60
done

validation_status=0
"$python_bin" "$runner" validate --official-root "$official_root" --output-root "$output_root" || validation_status=$?
"$python_bin" "$runner" report --official-root "$official_root" --output-root "$output_root"
exit "$validation_status"
