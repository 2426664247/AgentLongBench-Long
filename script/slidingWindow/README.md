# AgentLongBench normal100 Sliding Window (32K total prompt)

This is a no-compact, no-RAG baseline for the same normal100 samples used by
the CompactOnly and Compact+RAG runs.  Each answer uses the largest suffix of
rendered raw history that makes the **complete final prompt** no more than
32,768 tokens according to llama.cpp `/tokenize`.

The final answer uses Qwen3.6-27B `Q8_0`, context 262144, MTP=4, and enabled
thinking with a server-side reasoning budget of 10000.  The 32K budget includes
the task instruction, history-window wrapper, history suffix, question, and
answer wrapper; it is not a 32K-history-only setting.

## Remote run

```bash
ROOT=/root/data/longBenchData_Motivation_3round
PY=/root/miniconda3/bin/python
RUNNER="$ROOT/script/slidingWindow/run_sliding_window.py"
DATA="$ROOT/subsets/compact_only_normal100/data/compact_only_normal100.jsonl"
OUT="$ROOT/subsets/sliding_window_normal100_qwen32k_totalprompt_budget10k"

ROOT="$ROOT" THINKING_BUDGET=10000 bash "$ROOT/script/slidingWindow/start_llama_256k.sh"
curl -fsS -H 'Authorization: Bearer EMPTY' http://127.0.0.1:8000/v1/models
"$PY" "$RUNNER" self-test
"$PY" "$RUNNER" smoke --dataset-path "$DATA" --output-root "$OUT"

nohup "$PY" "$RUNNER" run \
  --dataset-path "$DATA" --output-root "$OUT" --continue-on-error \
  >"$ROOT/logs/sliding-window-normal100.log" 2>&1 < /dev/null &
echo $! >"$ROOT/run/sliding-window-normal100.pid"

nohup bash "$ROOT/script/slidingWindow/finalize_normal100.sh" \
  >"$ROOT/logs/sliding-window-normal100-finalize.log" 2>&1 < /dev/null &
echo $! >"$ROOT/run/sliding-window-normal100-finalize.pid"

"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" summarize --dataset-path "$DATA" --output-root "$OUT"
```

Every checkpoint records the full-history hash, retained-window start position,
suffix hash, exact final prompt token count, answer timing/usage, and local
evaluation.  `validate` requires exact expected-ID equality for answers and
evaluations; a terminal failure remains visible and receives score zero in the
fixed-100 summary.
