# AgentLongBench 512K：normal100 的 CompactOnly、Compact+RAG 与 Sliding Window 产物

本目录保存同一批 AgentLongBench 512K `normal100` 样本的三组已完成实验产物。样本按原始 `dataset_index` 升序从索引 `1–113` 中选取；Compact 系列的两轮 compact 都须自然结束、摘要至少 64 tokens、不是纯答案、compact 中不出现 question/RAG，且 checkpoint 与保留 tail 的 provenance 均通过验证。

因此，三组结果可以按同一固定的 100 条分母直接比较。

## 方法与共同设置

| 方法 | 最终输入 |
| --- | --- |
| Sliding Window（32K） | `最新历史后缀（完整最终 prompt <= 32,768） + Q` |
| CompactOnly | `S2 + 未压缩 tail + Q` |
| Compact+RAG | `S2 + 未压缩 tail + T960 + Q` |

两种方法都复用相同的两轮无问题 Codex compact 状态：两轮 compact prompt 中都不含 question 或 retrieval。推理为 Qwen3.6-27B `Q8_0` GGUF、262144 context、MTP=4、thinking 开启，最终回答的 reasoning budget 均为 10,000 tokens。

RAG 仅在最终回答阶段使用完整原始历史：Jina 8K embedding、Qwen2TokenizerFast 分块，`block_size=32`、`chunk_overlap=8`、严格 `top_k=960`。块先按 `(-similarity_score, chunk_index)` 选取，再按 `chunk_index` 升序重排后输入模型。

## 固定 100 条分母的结果

| 指标 | CompactOnly | Compact+RAG | 差值（RAG - Only） |
| --- | ---: | ---: | ---: |
| 平均得分 | 22.50% | 54.00% | +31.50 pp |
| Exact 正确率 | 22.00%（22/100） | 52.00%（52/100） | +30.00 pp |
| 回答完成数 | 100/100 | 99/100 | -1 |

Compact+RAG 的唯一最终回答失败样本为 `c7b30f8d13ee37839d5ce3dac1847b52d7cb253c8c304cda0fd8311d60b57486`：三次请求均没有可见 answer，因此按 0 分保留在固定 100 条分母中。100/100 条 RAG retrieval 均成功准备并通过 T960、时间顺序与 tokenizer/provenance 检查；`validation_report.json` 的 `passed=false` 仅反映这条缺少最终 answer/eval，不是检索校验失败。

### 按任务类型的 Exact 正确率

| 任务类型 | N | CompactOnly | Compact+RAG |
| --- | ---: | ---: | ---: |
| Count Correctness (Env) | 23 | 8.70% | 78.26% |
| Count Frequency (Env) | 10 | 0.00% | 40.00% |
| Count Frequency (Tool) | 22 | 45.45% | 36.36% |
| Find Duplicates (Tool) | 22 | 40.91% | 59.09% |
| Find Target Offsets (Tool) | 23 | 4.35% | 39.13% |

### 时延（秒）

| 阶段 | CompactOnly mean / median / P90 | Compact+RAG mean / median / P90 |
| --- | --- | --- |
| 每轮 compact TTFT | 457.45 / 457.42 / 458.17 | 复用同一两轮 compact 状态 |
| 每轮 compact request 总时长 | 616.91 / 593.66 / 737.52 | 复用同一两轮 compact 状态 |
| RAG retrieval | — | 7.33 / 7.32 / 7.60 |
| 最终回答 TTFT | 68.74 / 68.38 / 72.77 | 193.19 / 192.74 / 198.73 |
| 最终回答 request 总时长 | 140.34 / 122.46 / 241.36 | 294.00 / 298.05 / 392.48 |

RAG 的最终 prompt 经服务端 `/tokenize` 逐条预检：100 条均通过；prompt token 的最小值、中位数、最大值分别为 120,879 / 124,250 / 128,338。最大样本加上 20,000 的回答预算和 1,024 margin 后为 149,362，低于 262,144 context 上限。

## Sliding Window（32K 总 prompt）

Sliding Window 不运行 compact 或 RAG。每条只保留能让**完整最终 prompt** 经 llama.cpp `/tokenize` 计数后不超过 32,768 tokens 的最大原始历史后缀；instruction、窗口包装、history、question 与回答包装均计入该上限。模型仍为 Qwen3.6-27B `Q8_0`、262144 context、MTP=4、thinking 开启、reasoning budget=10,000。

| 指标 | Sliding Window |
| --- | ---: |
| 平均得分 | 25.00% |
| Exact 正确率 | 25.00%（25/100） |
| 回答完成数 | 100/100 |
| 校验 | 100/100，`passed=true` |
| 完整 prompt tokens（mean / median / P90） | 32,767.99 / 32,768 / 32,768 |
| 保留历史 tokens（mean / median / P90） | 32,655.81 / 32,657.5 / 32,664 |
| 回答 TTFT（秒，mean / median / P90） | 39.16 / 39.15 / 39.40 |
| 回答总时长（秒，mean / median / P90） | 106.60 / 92.18 / 206.18 |

| 任务类型 | N | Sliding Window Exact 正确率 |
| --- | ---: | ---: |
| Count Correctness (Env) | 23 | 13.04% |
| Count Frequency (Env) | 10 | 0.00% |
| Count Frequency (Tool) | 22 | 40.91% |
| Find Duplicates (Tool) | 22 | 59.09% |
| Find Target Offsets (Tool) | 23 | 0.00% |

完整的回答、评测、checkpoint、运行事件、manifest 与三份汇总位于 `sliding_window_normal100_qwen32k_totalprompt_budget10k/`；不复制原始 normal100 数据集。

## 目录与内容

```text
compact_only_normal100/
  data/compact_only_normal100.jsonl             # 100 条原始 normal100 样本，已按本次许可保存
  manifest/                                     # 选择条件、stable ID、哈希与原始索引
  output/answers/                               # 100 条 CompactOnly 最终答案
  output/eval/                                  # 100 条本地评测
  output/rounds/                                # S1、S2 摘要
  output/reuse/                                 # 可复用的 compact state
  output/checkpoints/, output/status/, output/summary/

compact_only_normal100_rag32_o8_t960/
  retrieval/final/                              # 100 个 T960 全历史 retrieval checkpoint
  answers/, eval/                               # Compact+RAG 最终答案与评测
  checkpoints/, manifests/, provenance/, status/, summary/

sliding_window_normal100_qwen32k_totalprompt_budget10k/
  answers/, eval/                               # 100 条 Sliding Window 最终答案与评测
  checkpoints/, manifests/, status/, summary/   # 窗口 provenance、事件与汇总
```

两个目录都不含原始 400 条母数据集或模型权重。`compact_only_normal100/data/` 仅是本次固定 100 条的原始 JSONL；它与 CompactOnly 结果绑定，也是 RAG 结果复用的同一输入。

## 完整性

本地解压前先验证远端压缩包 SHA-256，随后对以下 9 个关键文件逐一与远端 SHA-256 对比，均一致：normal100 原始 JSONL、CompactOnly selection/answers/eval/report，以及 Compact+RAG answers/eval/report/preflight。

- 原始 normal100 JSONL：`1f53d9ff0e27f2a314a9f8350a646d3e8026403099b9d517d2b5367b3d640c18`
- CompactOnly 汇总：`fc88bcb8fb69185bcdb2eae6f6eda132eeb7b9d8113c5ddd9b13a1f6bae2764c`
- Compact+RAG 汇总：`f94b06604ba4c46344924824773cca279272fc14eadec3ac3c84f3af4b0cb1ce`
