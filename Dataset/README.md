# AgentLongBench 512K Knowledge-Intensive 完整数据集

本目录保存 AgentLongBench 官方 **512K** 档中的全部 Knowledge-Intensive（KI）数据，用于 256K 上下文模型的分块、两轮压缩 Motivation 实验。

本版不再抽样，也不包含 Knowledge-Free（KF）数据：

| Setting | 含义 | 保留数量 |
|---|---|---:|
| `ki-c` | Knowledge-Intensive + Concise-Response | 200 |
| `ki-v` | Knowledge-Intensive + Verbose-Response | 200 |
| **合计** |  | **400** |

## 数据来源

- Hugging Face 数据集：`ign1s/AgentLongBench`
- 官方文件：`benchmark.tar.gz`
- 固定 revision：`7c32c2520a777ea51e3a8dcf9d94d524523be12f`
- 读取路径：`benchmark/ki-c/512k/**/*.jsonl` 和 `benchmark/ki-v/512k/**/*.jsonl`
- 选择策略：保留上述路径中的所有官方行，不抽样、不回填、不截断、不改写

每条数据完整保留官方顶层字段，包括 `messages`、`question`、`answer` 和任务相关字段。脚本不会额外生成一个包含长历史副本的 `raw` 字段。

## 官方细分及完整数量

| Task | `ki-c` | `ki-v` | 合计 |
|---|---:|---:|---:|
| `count_frequency_tool` | 25 | 25 | 50 |
| `find_duplicates_tool` | 25 | 25 | 50 |
| `find_target_offsets_tool` | 25 | 25 | 50 |
| `count_correctness_env` | 25 | 25 | 50 |
| `count_frequency_env` | 23 | 13 | 36 |
| `find_round_largest_value_env` | 12 | 20 | 32 |
| `weighted_summation_env` | 15 | 17 | 32 |
| `intersection` | 50 | 50 | 100 |
| **合计** | **200** | **200** | **400** |

输出顺序固定为：先 `ki-c` 后 `ki-v`；每个 setting 内按上表任务顺序；每个任务内保持官方文件行顺序。因此重建结果不依赖随机种子。

## 文件说明

| 文件 | 说明 | 是否提交 Git |
|---|---|---|
| `samples.jsonl` | 400 条完整实验数据 | 否，已由仓库根目录 `.gitignore` 忽略 |
| `manifest.jsonl` | 不含长历史正文的轻量清单，记录来源、任务、字符统计与哈希 | 是 |
| `dataset_summary.json` | 来源、完整分布、验证结果和产物哈希 | 是 |
| `SHA256SUMS.txt` | 目录核心文件的 SHA256 校验值 | 是 |
| `build_dataset.py` | 从官方压缩包完整重建数据的脚本 | 是 |
| `../.gitignore` | 仓库级忽略规则，覆盖完整样本和各目录的 Python 临时文件 | 是 |
| `.gitattributes` | 固定文本文件为 LF，避免跨平台换行破坏字节级校验 | 是 |

每条样本和 manifest 都带有以下关键元数据：

- `stable_sample_id`：由来源路径、官方 ID（缺失时用 `sample_id`）和来源行号生成的唯一稳定 ID；
- `setting`、`knowledge_setting=knowledge_intensive`、`response_style`；
- `length_bucket`、`target_length`、`actual_length`，均为 `512K`；
- `task_type`、`task_slug`、`task_category`、`task_row_index`；
- `source_repo`、`source_revision`、`source_path`、`source_line_index`；
- `selection_policy=all_official_rows_no_sampling`、`sampling_applied=false`、`quota_fallback=false`。

## 复现方法

如果本机已有官方压缩包：

```bash
python Dataset/build_dataset.py --archive /path/to/benchmark.tar.gz
```

不传 `--archive` 时，脚本会通过 `huggingface_hub` 按固定 revision 下载或复用缓存：

```bash
python Dataset/build_dataset.py
```

脚本会覆盖生成 `samples.jsonl`、`manifest.jsonl`、`dataset_summary.json` 和 `SHA256SUMS.txt`，并强制验证：

- 总行数为 400，且稳定 ID 全部唯一；
- 只有 `ki-c` 200 条和 `ki-v` 200 条，不含 KF；
- 八类任务的数量与上表完全一致；
- 所有样本均为 Knowledge-Intensive；
- 没有抽样，也没有 quota fallback。

## 两轮压缩实验建议

这些是官方 512K 档的完整原始样本，不是已经切好的 256K 输入块。此前按完整压缩模板测得，KI 样本的实际 prompt 大约为 502K–521K tokens，因此不应把整个样本直接交给 256K 模型。

建议按目标模型的实际 tokenizer，在完整 rollout round 边界附近设置两个切点，形成三个连续 chunk：

- 第一个切点约在 170K tokens；
- 第二个切点约在 340K tokens；
- 每个 chunk 加上压缩指令、已有摘要和安全余量后的完整 prompt，建议控制在 225K tokens 以内。

具体切点应以服务端 `/tokenize` 的实测值为准，并移动到最近的完整 round 边界，避免截断一轮工具调用或环境响应。

## 版本管理

完整 `samples.jsonl` 体积很大，不提交 Git。仓库只版本化构建脚本、README、轻量 manifest、统计摘要和校验文件；任何人都可以从固定的官方 revision 重建相同数据。
