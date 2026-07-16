# AgentLongBench 512K KI Compact-only

该目录实现可复用的两轮无问题 Compact-only 实验。两次压缩均使用 Codex 原始 checkpoint compact prompt，不包含最终问题或 RAG：

```text
S1 = Compact(history prefix 1)
S2 = Compact(S1 + history prefix 2)
Answer = S2 + uncompressed tail + Q
```

The original Codex checkpoint-compaction prompt is retained, with an explicit
conciseness suffix: it prohibits replaying individual turns/tool calls and
reasoning traces, requires deduplicating repeated facts, and caps the handoff
at 12 bullets and 1,200 tokens. The runner fingerprints the full prompt text
in every checkpoint, so outputs generated with an earlier prompt cannot be
mixed into the same output root.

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

## 时间口径（schema v2）

新启动的 runner 会把以下时间写入每条 checkpoint，并将 round/final 的主要字段同时写入对应 JSONL。时间戳为带毫秒和时区的本地墙钟时间；秒数均使用单调时钟计算。

- `summary_timing` / `answer_timing`：单次被接受模型请求的 `request_started_at`、`response_opened_at`、首个 SSE 事件、首个任意输出 token、首个 reasoning token、首个正文 token、流结束时间和相对秒数。为兼容旧结果，`ttft_sec` 保留并等于 `first_stream_token_sec`（首个 reasoning 或正文 token）。
- 上述模型计时还记录 SSE 行/事件数、服务端 usage 中报告的 prompt/completion/total tokens，以及基于服务端 completion token 数计算的输出速率。`first_*_sec` 包含本地请求、服务端排队和 prompt prefill；它不是纯 GPU prefill 时间。
- `summary_retry_timing` / `answer_retry_timing`：接受的是第几次尝试、失败尝试的类型/耗时、退避时间以及包含重试的总耗时。
- `round_timing`：carry tokenize、二分选择历史切点（包括 tokenization 调用数）、最终 prompt 构造、模型调用、summary 输出 tokenize、checkpoint/JSONL 写入和该轮端到端耗时。
- `answer_workflow_timing`：最终 prompt 构造和 tokenize、模型调用、evaluator、checkpoint/JSONL 写入及最终回答端到端耗时。
- `last_sample_invocation_timing`：一次 runner 进程对该样本的端到端耗时；断点恢复时会标识最终回答是否已存在。

`summary_timing.ttft_sec` 只表示首个任意输出 token。若要与旧实验的“首个可见正文”口径对比，应使用 `first_content_sec`；若比较 thinking 开始时间，则使用 `first_reasoning_sec`。旧 checkpoint 没有 schema v2 字段仍可安全恢复，但不会被回填为伪造的细粒度时间。

## 验证

```bash
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$OUT"
```

验证要求：恰好两份非空 summary、两轮 cursor 连续、compact 不见 question/RAG、S2 与 tail 覆盖完整历史、所有上下文预算安全、回答不为空且 evaluator 可解析。
