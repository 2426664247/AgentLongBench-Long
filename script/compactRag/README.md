# AgentLongBench 512K KI 三轮 Compact+RAG

本目录提供一个自包含的三轮 Compact+RAG runner，用 256K 模型处理 AgentLongBench 512K Knowledge-Intensive 数据。每轮只携带最新摘要和最新 RAG，严格执行三轮，不累计旧 RAG，也不自动改变 T30。

## 模型口径

- API/model 名：`qwen3.6-27b-fp8`
- 实际 llama.cpp 权重：`/root/data/models/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q8_0.gguf`
- 模型上下文：`262144`
- 单轮压缩输入上限：`232000`
- 压缩输出上限：`25000`
- 最终回答输出上限：`20000`
- Codex 原始 checkpoint compact prompt
- compression 和最终回答均开启 thinking；reasoning 不传入下一轮

API 名沿用旧 Compact 实验，虽然实际加载的是 Q8_0 GGUF；这两个名称不要混为同一种权重格式。

## 文件

- `run_three_round_compact_rag.py`：数据扫描、最长样例 smoke、正式运行、断点恢复与验证。
- `start_llama_256k.sh`：按旧 Compact 配置启动 256K llama-server/MTP4。
- `requirements.txt`：RAG Python 依赖。

## 38637 环境准备

```bash
export PYTHONNOUSERSITE=1
cd /root/data/longBenchData_Motivation_3round
VENV=/root/data/venvs/agentlongbench-3round
/root/miniconda3/bin/python -m venv --system-site-packages "$VENV"

# 38637 的内部 pip 镜像没有 transformers 5.12.1 要求的新版 regex。
# 只复用用户目录中的 regex；不要把整个 /root/.local 加进环境。
cp -a /root/.local/lib/python3.10/site-packages/regex \
  /root/.local/lib/python3.10/site-packages/regex-2026.7.10.dist-info \
  "$VENV/lib/python3.10/site-packages/"

"$VENV/bin/pip" install -r requirements.txt

"$VENV/bin/python" - <<'PY'
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('/root/data/models/sentence-transformers/all-MiniLM-L6-v2', device='cpu')
print(m.encode(['dependency smoke']).shape)
PY
```

验收输出应为 `(1, 384)`。不要直接使用 `/root/.local` 中的整套包；其中的 Torch 2.13 与系统 torchvision 0.25 冲突。上面的复制仅用于 38637 内部镜像的 `regex` 缺包；其他可正常访问 PyPI 的环境直接安装 `requirements.txt` 即可。

## 重建 400 条 KI 数据

服务器已有与本仓库固定 revision 完全相同的官方压缩包：

```bash
"$VENV/bin/python" Dataset/build_dataset.py \
  --archive /root/data/datasets/AgentLongBench/benchmark.tar.gz \
  --output-dir /root/data/longBenchData_Motivation_3round/data
```

归档 SHA256 为 `5414f8fc051ff0421cc7e8e09380b037ea1c4d6b0c6e8d5f94e87902aeb69d30`。应得到 KI-C 200 条、KI-V 200 条。完整 `samples.jsonl` 不提交 Git。

## 启动模型

```bash
ROOT=/root/data/longBenchData_Motivation_3round \
bash script/compactRag/start_llama_256k.sh
```

启动脚本不会杀死未知进程；如果 8000 端口已被占用会直接退出。MTP4 启动失败时也不会静默换模型。

## 自检与最长样例

```bash
PY=/root/data/venvs/agentlongbench-3round/bin/python
RUNNER=script/compactRag/run_three_round_compact_rag.py
DATA=/root/data/longBenchData_Motivation_3round/data/samples.jsonl
OUT=/root/data/longBenchData_Motivation_3round/outputs/longest_smoke

PYTHONNOUSERSITE=1 "$PY" "$RUNNER" self-test

PYTHONNOUSERSITE=1 "$PY" "$RUNNER" scan-longest \
  --dataset-path "$DATA" --output-root "$OUT"

PYTHONNOUSERSITE=1 "$PY" "$RUNNER" smoke-longest \
  --dataset-path "$DATA" --output-root "$OUT" \
  --embedding-model-path /root/data/models/sentence-transformers/all-MiniLM-L6-v2

PYTHONNOUSERSITE=1 "$PY" "$RUNNER" validate \
  --dataset-path "$DATA" --output-root "$OUT" --longest-only
```

`scan-longest` 会通过目标 llama `/tokenize` 精确扫描全部 400 条完整 Codex prompt。`smoke-longest` 会复用扫描结果，执行三轮摘要、三轮 T30 RAG、最终回答和本地评测。

## 正式运行 400 条

```bash
PYTHONNOUSERSITE=1 "$PY" "$RUNNER" run \
  --dataset-path "$DATA" \
  --output-root /root/data/longBenchData_Motivation_3round/outputs/formal400 \
  --embedding-model-path /root/data/models/sentence-transformers/all-MiniLM-L6-v2

PYTHONNOUSERSITE=1 "$PY" "$RUNNER" validate \
  --dataset-path "$DATA" \
  --output-root /root/data/longBenchData_Motivation_3round/outputs/formal400
```

可用 `--start-index`、`--limit` 或重复传入 `--question-id` 分片。checkpoint 位于输出目录的 `checkpoints/`；同一命令重跑会从最后完整阶段恢复。

## 硬性验证条件

- 每条样本恰好三轮；第三轮 cursor 必须到达历史结尾。
- 所有 compression prompt `<=232000`。
- `prompt + requested output + 1024 <=262144`。
- 每轮 RAG 必须严格包含 30 个 block，carry 必须 `<=70000`。
- summary 和 answer 非空且 `finish_reason != length`。
- 不裁剪 RAG，不增加第四轮；违反约束时显式失败。

## 38637 最长样例 Smoke

2026-07-16 在 38637 上对全部 400 条数据执行 `/tokenize` 精确扫描。最长样例为：

- `stable_sample_id`: `7290b3839ce4ae57558d414e8b60273c1e1a777de460a8797ddceb6e5772af7e`
- 官方 ID：`5_r29`，KI-V / Intersection，数据集第 356 条
- 原始历史：1,236,285 chars
- 完整 Codex prompt：520,963 tokens

三轮与最终回答实测如下。`prompt` 是 runner 对完整业务 prompt 调用 `/tokenize` 的结果；`API input` 还包含 llama chat template 的 10-token 包装开销。

| 阶段 | cursor chars | carry | prompt | API input | completion | 可见摘要 | RAG T30 估算 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 1 | 0 → 550,406 | 102 | 232,000 | 232,010 | 22,311 | 1,028 | 29,845 |
| Round 2 | 550,406 → 1,024,409 | 32,037 | 232,000 | 232,010 | 3,779 | 1,140 | 30,720 |
| Round 3 | 1,024,409 → 1,236,285 | 32,997 | 121,998 | 122,008 | 7,978 | 1,135 | 30,720 |
| Final answer | — | — | 33,090 | 33,100 | 2,312 | — | 30,720 |

三轮 summary 和最终 answer 的 `finish_reason` 均为 `stop`；每轮均返回严格 T30，第三轮 cursor 到达 EOF，独立 `validate --longest-only` 为 `passed: true`。本地 evaluator 成功解析，F1 为 `0.003231`；准确率不属于 smoke 的通过条件。

<!-- SMOKE_RESULTS -->
