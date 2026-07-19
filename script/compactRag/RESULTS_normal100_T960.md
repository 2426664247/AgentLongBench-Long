# AgentLongBench 512K Compact+RAG：normal100 T960 结果

运行完成于 2026-07-20，远端输出根：
`/root/data/longBenchData_Motivation_3round/subsets/compact_only_normal100_rag32_o8_t960`。

## 样本与方法

- 样本：最早的 100 条完全正常 CompactOnly 样本，原始 `dataset_index` 范围为 1–113；两轮 compact 都自然停止、摘要非纯答案、无 question/RAG 泄漏，且 S2/tail provenance 已验证。
- Compact：复用既有的两轮无问题 Codex compact 状态；不重跑 compact。
- 最终 RAG：完整原始历史检索，Jina 8K embedding，Qwen2TokenizerFast 分块，`block_size=32`、`overlap=8`、严格 `T960`。
- 排序：先按 `(-similarity_score, chunk_index)` 选出 960 块并保留 relevance rank，再按 `chunk_index` 递增输入模型。
- 最终回答：`S2 + 未压缩 tail + T960 retrieval + question`；Qwen3.6-27B Q8_0、262144 context、MTP=4、thinking 开启且 `--reasoning-budget=10000`。

## 上下文与 RAG 验证

- 100/100 条 T960 retrieval 完整通过：960 个唯一块、rank 1–960 完整、历史顺序严格递增、Jina 无截断、Qwen/Q8 tokenizer probe 一致。
- 100/100 条真实 `/tokenize` prompt preflight 通过；最终 prompt token 数最小/中位/最大为 120,879 / 124,250 / 128,338。
- 最坏样本加上 20,000 answer tokens 与 1,024 margin 后为 149,362，低于 262,144 context 上限。

## 最终结果（固定 100 条分母）

| 指标 | 结果 |
| --- | ---: |
| 完整 RAG checkpoint | 100 / 100 |
| 成功 answer + eval | 99 / 100 |
| 显式失败 | 1 / 100 |
| Mean score | **54.0%** |
| Exact accuracy | **52.0%** |

成功的 99 条单独计算时，mean score 为 54.55%，exact correct 为 52/99；正式结果仍按固定 100 条分母，失败条计 0。

| Question type | N | Mean score | Exact accuracy |
| --- | ---: | ---: | ---: |
| Count Correctness(Env) | 23 | 78.26% | 78.26% |
| Count Frequency(Env) | 10 | 40.00% | 40.00% |
| Count Frequency(Tool) | 22 | 36.36% | 36.36% |
| Find Duplicates(Tool) | 22 | 59.09% | 59.09% |
| Find Target Offsets(Tool) | 23 | 47.83% | 39.13% |

## 时间口径

- RAG retrieval：平均 7.33 秒/样本，中位 7.32 秒，P90 7.60 秒。
- 最终回答 TTFT：平均 193.19 秒，中位 192.74 秒，P90 198.73 秒。
- 最终回答 request 总时长：平均 294.00 秒，中位 298.05 秒，P90 392.48 秒。

## 失败与产物状态

唯一失败样本为 `c7b30f8d13ee37839d5ce3dac1847b52d7cb253c8c304cda0fd8311d60b57486`：三次尝试后仍没有可见 answer。它被保留在 terminal 状态并在汇总中计 0；其余 99 条均为 `finish_reason=stop`，并记录 10K thinking budget。

因此原始 `validation_report.json` 为 `passed=false`，原因仅是该条没有最终 answer/eval，不是静默漏算。完整远端产物（含 86MB retrieval JSON、checkpoint、answers、eval、状态与汇总）保留在上述路径；根据用户要求，本地大文件下载已停止。

关键结果文件的 SHA256：

- `answers/final.answers.jsonl`：`4b75a04fa810d6a777086d09f340815cb70863b167d330ca84119bd45fa726ac`
- `eval/final.eval.jsonl`：`70ddb4b71ccace361ea99319463c62f95c863e6dc7da469eb1bd315f7ec5e69f`
- `summary/subset_evaluation_report.json`：`f94b06604ba4c46344924824773cca279272fc14eadec3ac3c84f3af4b0cb1ce`
