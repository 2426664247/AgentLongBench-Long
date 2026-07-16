# AgentLongBench 512K KI Compact-only

该目录实现可复用的两轮无问题 Compact-only 实验。两次压缩均使用 Codex 原始 checkpoint compact prompt，不包含最终问题或 RAG：

```text
S1 = Compact(history prefix 1)
S2 = Compact(S1 + history prefix 2)
Answer = S2 + uncompressed tail + Q
```

## 固定配置

- API alias：`qwen3.6-27b-fp8`（历史接口名）
- 实际权重：`/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf`
- llama.cpp：`ctx=262144`、parallel 1、batch 256、ubatch 128、MTP4
- 每轮完整 compact prompt 上限：`232000`
- summary 上限：`25000`；最终回答上限：`20000`；安全边界：`1024`
- summary 和最终回答均开启 thinking；reasoning 不进入下一轮

`232000` 不是可用上下文的理论极限。按 `262144 - 25000 - 1024` 计算理论上限为 `236120`；这里保留约 4.1K 额外余量，固定为已验证的 232K 口径。

## 39009 运行

```bash
cd /root/data/longBenchData_Motivation_3round
ROOT=/root/data/longBenchData_Motivation_3round
PY=/root/miniconda3/bin/python
RUNNER=script/compactOnly/run_two_round_compact_only.py
DATA="$ROOT/data/samples.jsonl"
OUT="$ROOT/outputs/compact_only_256k_two_round_formal400"

ROOT="$ROOT" bash script/compactOnly/start_llama_256k.sh

"$PY" "$RUNNER" self-test
"$PY" "$RUNNER" scan-longest --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" smoke-longest --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$OUT" --longest-only

nohup "$PY" "$RUNNER" run \
  --dataset-path "$DATA" \
  --output-root "$OUT" \
  >"$ROOT/logs/compact-only-formal400.log" 2>&1 < /dev/null &
echo $! >"$ROOT/run/compact-only-formal400.pid"
```

重复执行同一命令会读取每条样本的原子 checkpoint；已完成的 summary 和 answer 不会重新请求模型。不要用旧 rolling-RAG 或其他 compact 配置的输出目录恢复。

## 输出与后续 RAG 复用

- `rounds/round1.summaries.jsonl`、`rounds/round2.summaries.jsonl`：S1/S2 全文、cursor、tokens、usage、timing 和哈希。
- `checkpoints/<stable_sample_id>.json`：每条样本的完整原子状态。
- `reuse/compact_states.jsonl`：后续 RAG 的稳定输入，包含 S2 全文、第二轮 cursor、压缩前缀和 tail 哈希。
- `answers/`、`eval/`、`manifests/`、`status/`、`summary/`：答案、评测、运行清单、状态和验证报告。

可复用状态在最终回答请求前写盘。以后无论使用全局 RAG，还是只检索 `history[:compacted_cursor]`，都可以从同一个 dataset 按 cursor 重建 tail，并直接复用 S2，不必重新压缩。

## 验证

```bash
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$OUT"
```

验证要求：恰好两份非空 summary、两轮 cursor 连续、compact 不见 question/RAG、S2 与 tail 覆盖完整历史、所有上下文预算安全、回答不为空且 evaluator 可解析。
