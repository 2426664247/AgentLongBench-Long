# AgentLongBench 512K KI 三轮 Compact+RAG

本目录提供自包含的三轮 Compact+RAG runner，用 256K Qwen3.6 模型处理 AgentLongBench 512K Knowledge-Intensive 数据。RAG 使用 Jina 8K embedding、与实际 Q8_0 GGUF 同源的 Qwen tokenizer、1024/128 分块和严格 T30；选出 T30 后按历史顺序送入压缩提示词。

## 固定口径

- API/model 名：`qwen3.6-27b-fp8`
- 实际推理权重：`/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf`
- 上下文：`262144`；compression input：`232000`；summary output：`25000`
- Codex 原始 checkpoint compact prompt，compression 和最终回答均开启 thinking
- RAG embedding：`jinaai/jina-embeddings-v2-small-en`
- Jina model revision：`44e7d1d6caec8c883c2d4b207588504d519788d0`
- Jina code revision：`f3ec4cf7de7e561007f27c9efc7148b0bd713f81`
- 分块 tokenizer：`Qwen2TokenizerFast`，路径 `/root/data/models/tokenizers/Qwen3.6-27B`
- RAG：Qwen tokens 1024/128、T30；相关度选取后按 `chunk_index` 升序输入模型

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

## 数据与模型服务

```bash
"$VENV/bin/python" Dataset/build_dataset.py \
  --archive /root/data/datasets/AgentLongBench/benchmark.tar.gz \
  --output-dir /root/data/longBenchData_Motivation_3round/data

ROOT=/root/data/longBenchData_Motivation_3round \
bash script/compactRag/start_llama_256k.sh
```

数据应为 KI-C 200 条、KI-V 200 条；官方归档 SHA256 为 `5414f8fc051ff0421cc7e8e09380b037ea1c4d6b0c6e8d5f94e87902aeb69d30`。RAG-only smoke 不需要启动 llama-server。

## RAG-only smoke

```bash
PY=/root/data/venvs/agentlongbench-3round-jina8k/bin/python
RUNNER=script/compactRag/run_three_round_compact_rag.py
DATA=/root/data/longBenchData_Motivation_3round/data/samples.jsonl
RAG_SMOKE=/root/data/longBenchData_Motivation_3round/outputs/jina8k_rag_smoke
LONGEST=7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e

"$PY" "$RUNNER" self-test
"$PY" "$RUNNER" rag-smoke \
  --dataset-path "$DATA" \
  --output-root "$RAG_SMOKE" \
  --question-id "$LONGEST"
```

`rag-smoke` 只执行 Qwen 分块、Jina embedding、T30 检索和结构验证，不调用压缩模型、最终回答或 evaluator。完整报告位于 `summary/rag_smoke.json`。

## 三轮 smoke 与正式 400 条

```bash
OUT=/root/data/longBenchData_Motivation_3round/outputs/jina8k_longest_smoke

"$PY" "$RUNNER" scan-longest --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" smoke-longest --dataset-path "$DATA" --output-root "$OUT"
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$OUT" --longest-only

FORMAL=/root/data/longBenchData_Motivation_3round/outputs/formal400_jina8k
"$PY" "$RUNNER" run --dataset-path "$DATA" --output-root "$FORMAL"
"$PY" "$RUNNER" validate --dataset-path "$DATA" --output-root "$FORMAL"
```

Jina/Qwen RAG 配置会写入 checkpoint 指纹。旧 MiniLM 或 `cl100k` 输出目录无法恢复，必须使用新的输出目录。正式运行仍可用 `--start-index`、`--limit` 或重复传入 `--question-id` 分片。

## 硬性验证条件

- 实际 embedding 类必须是 `JinaBertModel/JinaBertConfig`，维度 512，上限 8192。
- 所有 block/query 在 encode 前均检查 Jina token 长度；禁止截断。
- tokenizer 文件哈希固定，类型必须是 `Qwen2TokenizerFast`，Q8_0 probes 必须一致。
- Qwen chunk 最大 1024 tokens、overlap 128，严格 T30。
- T30 relevance rank 必须完整，送入 prompt 时 `chunk_index` 必须递增。
- 三轮实验仍要求 cursor 到 EOF、carry `<=70000`、输入预算安全且无 `finish_reason=length`。

## 39009 Jina RAG Smoke 实测

2026-07-16 在 39009 上对精确扫描得到的最长样例 `7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e` 执行完整历史 RAG-only smoke：

- 历史：1,236,285 chars，约 520,860 Qwen tokens
- Qwen chunks：582；最大 1,024 tokens，overlap 128
- 最大 Jina 输入：1,374 tokens，远低于 8,192；截断数 0
- embedding：`582 × 512`，全部有限且 L2 归一化
- T30 indices：`35, 49, 60, 76, 86, 96, 143, 149, 172, 194, 225, 236, 244, 255, 289, 301, 317, 339, 355, 364, 370, 380, 420, 450, 454, 493, 509, 516, 565, 581`
- CPU retrieval：517.73 秒
- Jina 类、Q8_0 tokenizer probes、严格 T30、rank 完整、历史时序、前缀归属和配置指纹检查全部通过

<!-- JINA_RAG_SMOKE_RESULTS -->
