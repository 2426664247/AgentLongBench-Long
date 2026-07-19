# AgentLongBench 512K KI 两轮 Compact + 最终 GPU RAG

本目录提供自包含 runner，用 256K Qwen3.6 模型处理 AgentLongBench 512K Knowledge-Intensive 数据。流程固定为：先在空闲 A40 上预计算参数化的最终 RAG，再执行两次不带 question/RAG 的 Codex checkpoint compact，最后回答 `S2 + tail + final retrieval + Q`。

RAG 语料固定为完整原始历史：`retrieve(full_history, Q)`。它只在最终回答出现，不会进入两次 compact。`top_k`、block size 与 overlap 属于 checkpoint 指纹；若后续要做不同 retrieval 规模或“只检索已压缩前缀”的 KVMem 消融，必须新建输出根，不能覆盖已有 checkpoint。

## 固定口径

- API/model 名：`qwen3.6-27b-fp8`
- 实际推理权重：`/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf`
- 上下文：`262144`；compression input：`232000`；summary output：`25000`
- 两次 Codex 原始 checkpoint compact prompt；两次 compact 都不带 question 和 retrieval，compact 与最终回答均开启 thinking
- 最终回答：`S2 + 未压缩 tail + 全局 final retrieval + Q`
- RAG embedding：`jinaai/jina-embeddings-v2-small-en`
- Jina model revision：`44e7d1d6caec8c883c2d4b207588504d519788d0`
- Jina code revision：`f3ec4cf7de7e561007f27c9efc7148b0bd713f81`
- 分块 tokenizer：`Qwen2TokenizerFast`，路径 `/root/data/models/tokenizers/Qwen3.6-27B`
- RAG：Qwen tokens 1024/128、T30；先按相关度选取、再按 `chunk_index` 升序输入最终回答
- 预计算设备：CUDA；默认 batch size `32`。CUDA 不可用时直接失败，不退回 CPU。

API alias 中的 `fp8` 是旧实验接口名，不代表实际推理权重。Q8_0 GGUF 目录只有 GGUF 文件，无法直接由 Hugging Face `AutoTokenizer` 加载；tokenizer-only 目录来自同源 HF 文件，其 token IDs 已与 Q8_0 llama.cpp `/tokenize` 核对一致。

## 39009 环境和模型准备

```bash
export PYTHONNOUSERSITE=1
cd /root/data/longBenchData_Motivation_3round
VENV=/root/data/venvs/agentlongbench-3round-jina8k
HF_CACHE=/root/data/hf-cache/jina8k-pinned

/root/miniconda3/bin/python -m venv --system-site-packages "$VENV"
PIP_CACHE_DIR=/root/data/pip-cache "$VENV/bin/pip" install -r script/compactRag/requirements.txt

mkdir -p /root/data/models/tokenizers/Qwen3.6-27B
cp /root/data/models/Qwen3.6-27B-FP8/{tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,config.json} \
  /root/data/models/tokenizers/Qwen3.6-27B/

mkdir -p /root/data/models/jinaai
if [[ ! -d /root/data/models/jinaai/jina-embeddings-v2-small-en ]]; then
  cp -a /root/data/FourDatasetsMotivation/models/jina-embeddings-v2-small-en \
    /root/data/models/jinaai/jina-embeddings-v2-small-en
fi
sha256sum /root/data/models/jinaai/jina-embeddings-v2-small-en/model.safetensors

JINA_IMPL=$(HF_ENDPOINT=https://hf-mirror.com HF_HOME="$HF_CACHE" \
  /root/miniconda3/bin/hf download jinaai/jina-bert-implementation \
  --revision f3ec4cf7de7e561007f27c9efc7148b0bd713f81 \
  --include configuration_bert.py --include modeling_bert.py \
  --cache-dir "$HF_CACHE/hub" --quiet)

JINA_MODEL=/root/data/models/jinaai/jina-embeddings-v2-small-en
cp -L "$JINA_IMPL/configuration_bert.py" "$JINA_MODEL/configuration_bert.py"
cp -L "$JINA_IMPL/modeling_bert.py" "$JINA_MODEL/modeling_bert.py"
"$VENV/bin/python" - <<'PY'
import json
p = '/root/data/models/jinaai/jina-embeddings-v2-small-en/config.json'
x = json.load(open(p))
x['auto_map'] = {
    'AutoConfig': 'configuration_bert.JinaBertConfig',
    'AutoModelForMaskedLM': 'modeling_bert.JinaBertForMaskedLM',
    'AutoModel': 'modeling_bert.JinaBertModel',
    'AutoModelForSequenceClassification': 'modeling_bert.JinaBertForSequenceClassification',
}
open(p, 'w').write(json.dumps(x, indent=2) + '\n')
PY
```

Jina 权重 SHA256 必须为 `c9a9a7ec012d01efd780474fbb65e25917f3a2aebdff84b5f87daa00f7e90b27`。固定实现文件会复制进模型目录并校验哈希，保证离线加载不会访问浮动的 `main`。不要把 Transformers 升到 5.12.1：该版本已移除 Jina 固定实现所需的 `transformers.onnx`。不要使用 `/root/.local` 中的 Torch 2.13。

运行 runner 前固定离线环境：

```bash
export PYTHONNOUSERSITE=1
export HF_HOME=/root/data/hf-cache/jina8k-pinned
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## 数据与最终 RAG 预计算

```bash
"$VENV/bin/python" Dataset/build_dataset.py \
  --archive /root/data/datasets/AgentLongBench/benchmark.tar.gz \
  --output-dir /root/data/longBenchData_Motivation_3round/data

PY=/root/data/venvs/agentlongbench-3round-jina8k/bin/python
RUNNER=script/compactRag/run_three_round_compact_rag.py
DATA=/root/data/longBenchData_Motivation_3round/data/samples.jsonl
FORMAL=/root/data/longBenchData_Motivation_3round/outputs/formal400_final_rag_gpu

"$PY" "$RUNNER" prepare-final-rag \
  --dataset-path "$DATA" \
  --output-root "$FORMAL" \
  --embedding-device cuda \
  --embedding-batch-size 32
```

数据应为 KI-C 200 条、KI-V 200 条；官方归档 SHA256 为 `5414f8fc051ff0421cc7e8e09380b037ea1c4d6b0c6e8d5f94e87902aeb69d30`。`prepare-final-rag` 不启动或调用 llama-server；它顺序处理样本，将由当前 `top_k` 决定的最终 retrieval checkpoint 写入 `retrieval/final/<stable_sample_id>.json`。历史、question 或 RAG 配置指纹变化时只重算受影响样本。

完成此阶段后，才启动 Qwen：

```bash
ROOT=/root/data/longBenchData_Motivation_3round \
bash script/compactRag/start_llama_256k.sh
```

## RAG-only smoke

```bash
PY=/root/data/venvs/agentlongbench-3round-jina8k/bin/python
RUNNER=script/compactRag/run_three_round_compact_rag.py
DATA=/root/data/longBenchData_Motivation_3round/data/samples.jsonl
RAG_SMOKE=/root/data/longBenchData_Motivation_3round/outputs/jina8k_rag_smoke_cuda32
LONGEST=7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e

"$PY" "$RUNNER" self-test
"$PY" "$RUNNER" rag-smoke \
  --dataset-path "$DATA" \
  --output-root "$RAG_SMOKE" \
  --question-id "$LONGEST" \
  --embedding-device cuda \
  --embedding-batch-size 32
```

`rag-smoke` 只执行 Qwen 分块、Jina embedding、当前 `top_k` 的检索和结构验证，不调用压缩模型、最终回答或 evaluator。完整报告位于 `summary/rag_smoke.json`。

## 两轮 Compact + 最终回答 smoke 与正式 400 条

```bash
OUT=/root/data/longBenchData_Motivation_3round/outputs/jina8k_longest_smoke

"$PY" "$RUNNER" prepare-final-rag \
  --dataset-path "$DATA" \
  --output-root "$OUT" \
  --question-id "$LONGEST" \
  --embedding-device cuda \
  --embedding-batch-size 32

# 在上一步结束后启动 llama-server。
ROOT=/root/data/longBenchData_Motivation_3round \
  bash script/compactRag/start_llama_256k.sh
"$PY" "$RUNNER" scan-longest --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" smoke-longest --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$OUT" --longest-only

"$PY" "$RUNNER" run --dataset-path "$DATA" --output-root "$FORMAL"
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$FORMAL"
```

Jina/Qwen RAG 配置会写入 checkpoint 指纹。`run` 和 `smoke-longest` 不加载 Jina、不进行在线检索；若缺少有效的当前参数 retrieval checkpoint 或成功的最终 prompt preflight 会直接报错。旧 rolling-RAG、MiniLM 或 `cl100k` 输出目录无法恢复，必须使用新的输出目录。`prepare-final-rag`、`preflight-final-prompts` 与 `run` 都支持 `--start-index`、`--limit` 或重复传入 `--question-id` 分片。

## 硬性验证条件

- 实际 embedding 类必须是 `JinaBertModel/JinaBertConfig`，维度 512，上限 8192。
- 所有 block/query 在 encode 前均检查 Jina token 长度；禁止截断。
- tokenizer 文件哈希固定，类型必须是 `Qwen2TokenizerFast`，Q8_0 probes 必须一致。
- Qwen chunk 上限、overlap 与 `top_k` 由运行参数冻结；每个 checkpoint 必须严格符合其指纹。
- relevance rank 必须完整，送入 prompt 时 `chunk_index` 必须递增；其来源必须是完整原始历史。
- 两份 compact summary 都必须标记为 no-question/no-retrieval；最终回答使用的 tail 必须与第二轮 cursor 连续且哈希一致。
- 两轮 compact、最终回答均需满足上下文预算安全、carry `<=70000` 且无 `finish_reason=length`。

## 39009 Jina RAG Smoke 实测

2026-07-16 在 39009 上对精确扫描得到的最长样例 `7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e` 执行完整历史 RAG-only smoke：

- 历史：1,236,285 chars，约 520,860 Qwen tokens
- Qwen chunks：582；最大 1,024 tokens，overlap 128
- 最大 Jina 输入：1,374 tokens，远低于 8,192；截断数 0
- embedding：`582 × 512`，全部有限且 L2 归一化
- T30 indices：`35, 49, 60, 76, 86, 96, 143, 149, 172, 194, 225, 236, 244, 255, 289, 301, 317, 339, 355, 364, 370, 380, 420, 450, 454, 493, 509, 516, 565, 581`
- CPU retrieval（旧测量）：517.73 秒
- GPU retrieval（A40、batch 32）：核心分块/embedding/T30 `6.54` 秒；Python 冷启动端到端 `20` 秒
- Jina 类、CUDA、Q8_0 tokenizer probes、严格 T30、rank 完整、历史时序、完整历史归属和配置指纹检查全部通过

<!-- JINA_RAG_SMOKE_RESULTS -->

## CompactOnly normal-100：32/8/T960 variant

For the fully normal 100-sample CompactOnly subset, use final-only global
history Jina RAG with `--rag-top-k 960 --rag-block-size 32
--rag-chunk-overlap 8`. This is strict T960 (at most 30,720 raw Qwen retrieval
tokens), not T30. Select by `(-similarity_score, chunk_index)`, retain ranks
1–960, then order the selected blocks by ascending `chunk_index` before writing
the checkpoint or constructing the final prompt.

Use a fresh root such as `compact_only_normal100_rag32_o8_t960`. The prior
`compact_only_normal100_rag32` output is a completed T30 run and must not be
reused. Copy only the validated two-round compact states, run `rag-smoke`, then
run `prepare-final-rag` on CUDA with batch size 32. Before any answer request,
start Qwen and run `preflight-final-prompts` over all 100 samples; it uses the
real `/tokenize` endpoint, records no prompt text, and rejects every answer if
any `prompt + 20,000 output + 1,024 margin` exceeds 262,144.

```bash
ROOT=/root/data/longBenchData_Motivation_3round
PY=/root/data/venvs/agentlongbench-3round-jina8k/bin/python
DATA="$ROOT/subsets/compact_only_normal100/data/compact_only_normal100.jsonl"
SOURCE="$ROOT/subsets/compact_only_normal100/output"
OUT="$ROOT/subsets/compact_only_normal100_rag32_o8_t960"
RUNNER="$ROOT/script/compactRag/run_three_round_compact_rag.py"

PYTHONNOUSERSITE=1 "$PY" "$ROOT/script/compactRag/reuse_compactonly_checkpoints.py" \
  --dataset-path "$DATA" --source-compact-root "$SOURCE" --destination-root "$OUT" \
  --rag-top-k 960 --rag-block-size 32 --rag-chunk-overlap 8
PYTHONNOUSERSITE=1 "$PY" "$RUNNER" rag-smoke --dataset-path "$DATA" --output-root "$OUT" \
  --embedding-device cuda --embedding-batch-size 32 \
  --rag-top-k 960 --rag-block-size 32 --rag-chunk-overlap 8
PYTHONNOUSERSITE=1 "$PY" "$RUNNER" prepare-final-rag --dataset-path "$DATA" --output-root "$OUT" \
  --embedding-device cuda --embedding-batch-size 32 \
  --rag-top-k 960 --rag-block-size 32 --rag-chunk-overlap 8

ROOT="$ROOT" THINKING_BUDGET=10000 bash "$ROOT/script/compactOnly/start_llama_256k.sh"
PYTHONNOUSERSITE=1 "$PY" "$RUNNER" preflight-final-prompts --dataset-path "$DATA" --output-root "$OUT" \
  --rag-top-k 960 --rag-block-size 32 --rag-chunk-overlap 8
PYTHONNOUSERSITE=1 "$PY" "$RUNNER" run --dataset-path "$DATA" --output-root "$OUT" \
  --continue-on-error --rag-top-k 960 --rag-block-size 32 --rag-chunk-overlap 8
```

The final answer must use the same server-side `--reasoning-budget 10000` as
the CompactOnly answer stage. Each final checkpoint records this policy,
`S2 + tail + final retrieval + question` as its prompt mode, and the answer
timing. The `run` command refuses to answer without a matching successful
preflight and verifies that the final prompt hash/token count still match it.
After `validate`, run `summarize_compact_rag_subset.py` with the subset JSONL
and RAG output root to write a denominator-fixed report: missing/failed final
answers count as zero in the 100-sample mean score and exact accuracy.

已完成的 normal-100 T960 结果见 [RESULTS_normal100_T960.md](RESULTS_normal100_T960.md)。
