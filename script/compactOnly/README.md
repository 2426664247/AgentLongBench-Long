# AgentLongBench 512K KI Compact-only

该目录实现可复用的两轮无问题 Compact-only 实验。两次压缩均使用 Codex 原始 checkpoint compact prompt，不包含最终问题或 RAG：

```text
S1 = Compact(history prefix 1)
S2 = Compact(S1 + history prefix 2)
Answer = S2 + uncompressed tail + Q
```

The compact prompt is the unmodified default from the public `openai/codex`
repository. It deliberately has no summary-length or bullet cap, so the
visible handoff can retain all material context. The runner fingerprints the
full prompt text in every checkpoint, so outputs generated with an earlier
prompt cannot be mixed into the same output root.

## 固定配置

- API alias：`qwen3.6-27b-fp8`（历史接口名）
- 实际权重：`/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf`
- llama.cpp：`ctx=262144`、parallel 1、batch 256、ubatch 128、MTP4
- 每轮完整 compact prompt 上限：`232000`
- summary 上限：`25000`；最终回答上限：`20000`；安全边界：`1024`
- 两轮 compact 与最终回答均开启 thinking，并在 server 侧固定为 `10000` thinking token 上限；reasoning 不进入下一轮。

`232000` 不是可用上下文的理论极限。按 `262144 - 25000 - 1024` 计算理论上限为 `236120`；这里保留约 4.1K 额外余量，固定为已验证的 232K 口径。

## 38637 隔离反向 Smoke

`38637` 与 `39009` 是不同的计算实例和不同的 A40，但两边挂载同一个 `/root/data` Lustre 共享盘。`39009` 正在从数据集前端运行正式 Compact；不要覆盖共享盘上的 runner、PID、日志或正式输出。反向 smoke 的代码和所有写入均放在 `38637` 实例本地的 `/root/compactonly_reverse_38637`，只读复用共享数据、模型和 llama.cpp。

该 runner 的默认顺序固定为原始数据集索引 `400 -> 1`。`--start-index` 表示反向遍历中的 1-based 偏移，因此 `--start-index 1 --limit 1` 只选择原始第 400 条；输出记录中的 `dataset_index` 仍是原始索引。多个 `--question-id` 命中的样本同样按原始索引降序处理。

```bash
ISOLATED=/root/compactonly_reverse_38637
PY=/root/miniconda3/bin/python
RUNNER="$ISOLATED/script/compactOnly/run_two_round_compact_only.py"
DATA=/root/data/longBenchData_Motivation_3round/data/samples.jsonl
OUT="$ISOLATED/outputs/smoke_reverse_last"

# 阶段 A：第 400 条的两轮 Compact。
ROOT="$ISOLATED" THINKING_BUDGET=10000 \
  bash "$ISOLATED/script/compactOnly/start_llama_256k.sh"
"$PY" "$RUNNER" self-test
"$PY" "$RUNNER" compact-only \
  --dataset-path "$DATA" --output-root "$OUT" --limit 1
"$PY" "$RUNNER" validate-compactions \
  --dataset-path "$DATA" --output-root "$OUT" --limit 1

# 阶段 B：复用 S2 + tail 生成最终答案。
ROOT="$ISOLATED" bash "$ISOLATED/script/compactOnly/stop_llama_256k.sh"
ROOT="$ISOLATED" THINKING_BUDGET=10000 \
  bash "$ISOLATED/script/compactOnly/start_llama_256k.sh"
"$PY" "$RUNNER" answer-only \
  --dataset-path "$DATA" --output-root "$OUT" --limit 1
"$PY" "$RUNNER" validate \
  --dataset-path "$DATA" --output-root "$OUT" --limit 1
ROOT="$ISOLATED" bash "$ISOLATED/script/compactOnly/stop_llama_256k.sh"
```

Smoke 的首条事件必须是 `dataset_index=400`、`stable_sample_id=7ff3038d5959729d6564b79b8caaab78904e82fd17b51ce50cde029adb0cc553`。隔离目录不得用于 39009 的正序正式任务，也不得与任何共享输出目录混用。

## 39009 分阶段运行

```bash
cd /root/data/longBenchData_Motivation_3round
ROOT=/root/data/longBenchData_Motivation_3round
PY=/root/miniconda3/bin/python
RUNNER=script/compactOnly/run_two_round_compact_only.py
DATA="$ROOT/data/samples.jsonl"
OUT="$ROOT/outputs/compact_only_256k_two_round_budget10k_formal400"

# 阶段 A：只做两轮 Compact。启动脚本默认 THINKING_BUDGET=10000。
ROOT="$ROOT" THINKING_BUDGET=10000 bash script/compactOnly/start_llama_256k.sh

"$PY" "$RUNNER" self-test
"$PY" "$RUNNER" compact-only \
  --dataset-path "$DATA" \
  --output-root "$OUT" \
  --question-id 7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e \
  --question-id f4ecff3bc34c09c907c3ea50c8257b26d62bbbf956e4148f1aead3802271a8d9
"$PY" "$RUNNER" validate-compactions --dataset-path "$DATA" --output-root "$OUT" \
  --question-id 7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e \
  --question-id f4ecff3bc34c09c907c3ea50c8257b26d62bbbf956e4148f1aead3802271a8d9

nohup "$PY" "$RUNNER" compact-only \
  --dataset-path "$DATA" \
  --output-root "$OUT" \
  --continue-on-error \
  >"$ROOT/logs/compact-only-budget10k-formal400.log" 2>&1 < /dev/null &
echo $! >"$ROOT/run/compact-only-budget10k-formal400.pid"

# 阶段 A 全部完成并通过 validate-compactions 后，停止带 budget 的 server。
ROOT="$ROOT" bash script/compactOnly/stop_llama_256k.sh

# 阶段 B：保持 10K thinking 上限，只从已有 S2 + tail 生成最终答案。
ROOT="$ROOT" THINKING_BUDGET=10000 bash script/compactOnly/start_llama_256k.sh
nohup "$PY" "$RUNNER" answer-only \
  --dataset-path "$DATA" \
  --output-root "$OUT" \
  --continue-on-error \
  >"$ROOT/logs/compact-only-answer-formal400.log" 2>&1 < /dev/null &
echo $! >"$ROOT/run/compact-only-answer-formal400.pid"
```

`compact-only` 只写 S1、S2 与可复用 compact state；`answer-only` 不会发起 compact 请求，缺少完整两轮 checkpoint 时会显式失败。重复执行同一命令会读取每条样本的原子 checkpoint；已完成的 summary 和 answer 不会重新请求模型。不要用旧 rolling-RAG、不同 thinking budget 或其他 compact 配置的输出目录恢复。

正式全量命令使用 `--continue-on-error`：单条样本在三次 API 尝试后仍失败，或出现 `length`、空输出、cursor/上下文不变量错误时，会写入 `status/terminal.jsonl` 并继续下一条。批次结束后会写 `status/batch_failures.json`，验证报告标记为失败且进程返回非零；因此失败不会中断其余样本，也不会被静默忽略。smoke 默认不加该参数，保持 fail-fast。

## 输出与后续 RAG 复用

- `rounds/round1.summaries.jsonl`、`rounds/round2.summaries.jsonl`：S1/S2 全文、cursor、tokens、usage、timing、thinking budget 和哈希。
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

## Normal-100 answer-only evaluation

`build_compact_only_subset.py` creates an isolated bundle containing the first
100 fully normal CompactOnly samples in ascending original dataset order. A
sample is eligible only when both rounds stopped naturally, both summaries are
non-empty and at least 64 Qwen tokens, neither compact prompt saw a question or
retrieval, and the copied checkpoint/S2/tail provenance validates against the
source dataset. The builder never changes its source output root and refuses
to overwrite a bundle.

The canonical normal100 identities are documented in
[`Dataset/NORMAL100_SELECTION.md`](../../Dataset/NORMAL100_SELECTION.md). To
materialize exactly those 100 IDs from a rebuilt 400-row dataset without
rerunning compact, use `materialize_selection_manifest.py`; the builder below
instead reproduces the original quality-gated selection procedure and may only
produce the same IDs when its source compact artifacts match.

```bash
ROOT=/root/data/longBenchData_Motivation_3round
PY=/root/miniconda3/bin/python
RUNNER="$ROOT/script/compactOnly/run_two_round_compact_only.py"
BUILDER="$ROOT/script/compactOnly/build_compact_only_subset.py"
REPORTER="$ROOT/script/compactOnly/summarize_compact_only_subset.py"
SOURCE_DATA="$ROOT/data/samples.jsonl"
SOURCE_OUT="$ROOT/outputs/compact_only_256k_two_round_budget10k_formal400"
BUNDLE="$ROOT/subsets/compact_only_normal100"

"$PY" "$BUILDER" \
  --dataset-path "$SOURCE_DATA" \
  --source-output-root "$SOURCE_OUT" \
  --destination-root "$BUNDLE" \
  --count 100 --min-summary-tokens 64

# The compact server and answer server both enforce the same 10K thinking cap.
ROOT="$ROOT" THINKING_BUDGET=10000 bash "$ROOT/script/compactOnly/start_llama_256k.sh"
SMOKE_ID=$("$PY" -c "import json; print(json.loads(open('$BUNDLE/manifest/selected_samples.jsonl', encoding='utf-8').readline())['stable_sample_id'])")
"$PY" "$RUNNER" answer-only \
  --dataset-path "$BUNDLE/data/compact_only_normal100.jsonl" \
  --output-root "$BUNDLE/output" --question-id "$SMOKE_ID"
"$PY" "$RUNNER" validate \
  --dataset-path "$BUNDLE/data/compact_only_normal100.jsonl" \
  --output-root "$BUNDLE/output" --question-id "$SMOKE_ID"

# The completed smoke checkpoint is reused; this requests answers only for the remaining samples.
nohup "$PY" "$RUNNER" answer-only \
  --dataset-path "$BUNDLE/data/compact_only_normal100.jsonl" \
  --output-root "$BUNDLE/output" --continue-on-error \
  >"$ROOT/logs/compact-only-normal100-answer.log" 2>&1 < /dev/null &
echo $! >"$ROOT/run/compact-only-normal100-answer.pid"

"$PY" "$RUNNER" validate \
  --dataset-path "$BUNDLE/data/compact_only_normal100.jsonl" \
  --output-root "$BUNDLE/output"
"$PY" "$REPORTER" --subset-root "$BUNDLE"
```

The answer stage does not issue a compact request. It uses `S2 + tail + Q`,
records `thinking_budget_tokens=10000` in every final record, and the report
contains end-to-end mean score, exact accuracy, per-task results, failures, and
compact/answer TTFT and request-duration distributions.

阶段 A 可使用 `validate-compactions`，只检查两份 summary、cursor、thinking budget provenance、无 question/RAG 泄漏和 S2/tail 覆盖；阶段 B 完成后使用 `validate`，额外检查最终回答与 evaluator。
