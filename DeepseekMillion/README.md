# DeepseekMillion：AgentLongBench 1M KI 100 条子集

本目录为后续 DeepSeek 1M 上下文实验准备一份可复现的 100 条数据子集。

## 数据范围

- 数据集：`ign1s/AgentLongBench`
- 固定 revision：`7c32c2520a777ea51e3a8dcf9d94d524523be12f`
- 官方长度档：`1M`
- 任务范围：Knowledge-Intensive（`ki-c` 与 `ki-v`）
- 官方候选数：400 条
- 最终选择数：100 条

这里的 `1M` 是 AgentLongBench 官方 bucket 标签。它不等于已经用目标 DeepSeek 模型 tokenizer 验证过的精确 prompt token 数；正式实验前仍需对最终 prompt 做 tokenizer/API preflight。

## 抽样方法

抽样先固定每种回答风格 50 条，再按该 setting 内 8 个任务的官方数量做 Hamilton 最大余数法比例配额。每个 `setting × task` 组内按

```text
SHA256("deepseek-million-agentlongbench-1m-ki-v1|<stable_sample_id>")
```

排序并选择配额内样本。最终结果不依赖 Python 随机数实现，也不会因文件遍历顺序变化。

选择分布如下：

| Task | `ki-c` | `ki-v` | 合计 |
|---|---:|---:|---:|
| `count_frequency_tool` | 7 | 6 | 13 |
| `find_duplicates_tool` | 6 | 6 | 12 |
| `find_target_offsets_tool` | 6 | 6 | 12 |
| `count_correctness_env` | 6 | 6 | 12 |
| `count_frequency_env` | 5 | 4 | 9 |
| `find_round_largest_value_env` | 4 | 5 | 9 |
| `weighted_summation_env` | 3 | 4 | 7 |
| `intersection` | 13 | 13 | 26 |
| **合计** | **50** | **50** | **100** |

按任务大类汇总为：`tool_response=37`、`env_response=37`、`final_guess=26`。

## 文件说明

| 文件 | 说明 |
|---|---|
| `samples.jsonl` | 100 条完整官方样本及选择/来源元数据；体积大，已由仓库根目录 `.gitignore` 忽略 |
| `manifest.jsonl` | 不含长历史正文的轻量清单，用于 ID、分布与来源核验 |
| `dataset_summary.json` | 来源版本、抽样规则、配额、验证结果和产物哈希 |
| `SHA256SUMS.txt` | 核心文件的 SHA256 校验值 |
| `build_subset.py` | 从固定官方压缩包重建全部产物的脚本 |

样本和 manifest 使用同一顺序，并保留以下关键字段：

- `dataset_index`：本子集内连续编号 `1..100`
- `source_dataset_index`：1M KI 400 条候选集中的规范顺序编号
- `stable_sample_id`：由数据集名、官方来源路径、官方 ID 和来源行号生成
- `setting`、`response_style`、`task_slug`、`task_category`
- `length_bucket=1M`、`source_path`、`source_line_index`
- `selection_policy`、`selection_seed`、`selection_rank_within_group`
- `official_sample_sha256`：选中前官方原始对象的规范 JSON 哈希

## 重建方法

使用 Hugging Face 本地缓存或自动下载：

```bash
python DeepseekMillion/build_subset.py
```

也可以显式指定官方压缩包：

```bash
python DeepseekMillion/build_subset.py --archive /path/to/benchmark.tar.gz
```

脚本会强制校验固定压缩包 SHA256，并验证：

- `samples.jsonl` 与 `manifest.jsonl` 都恰好为 100 条；
- `stable_sample_id` 为 100 个唯一值，两个文件的 ID 顺序完全一致；
- 所有来源路径均属于官方 `/1M/`；
- 仅包含 KI，且 `ki-c=50`、`ki-v=50`；
- 16 个分层配额全部准确，无 quota fallback。
