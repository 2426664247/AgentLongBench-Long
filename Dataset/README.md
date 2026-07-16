# AgentLongBench 512K 四设置配对抽样集

本目录保存从官方 `ign1s/AgentLongBench` 数据集 512K 长度桶中抽取的 400 条样本，用于 256K 模型上的分块、两层压缩 Motivation 实验。数据覆盖四个设置，每个设置固定 100 条：

| Setting | 含义 | 样本数 |
|---|---|---:|
| `ki-c` | Knowledge-Intensive + Concise-Response | 100 |
| `ki-v` | Knowledge-Intensive + Verbose-Response | 100 |
| `kf-c` | Knowledge-Free + Concise-Response | 100 |
| `kf-v` | Knowledge-Free + Verbose-Response | 100 |
| **合计** |  | **400** |

## 数据来源

- Hugging Face 数据集：`ign1s/AgentLongBench`
- 官方文件：`benchmark.tar.gz`
- 固定源 revision：`7c32c2520a777ea51e3a8dcf9d94d524523be12f`
- 只读取路径 `benchmark/<setting>/512k/**.jsonl`
- 抽样种子：`20260709`，与之前 FourDatasetsMotivation 实验保持一致

本子集完整保留官方样本字段，包括 `messages`、`question`、`answer` 和任务相关字段。抽样过程不截断历史、不改写实体、不改变答案，也不使用较短长度桶回填。

## 官方细分与抽样配额

每个 setting 的 512K 桶包含三大任务类别、八个 question type：

```text
512k/
├── tool_response/
│   ├── count_frequency_tool.jsonl
│   ├── find_duplicates_tool.jsonl
│   └── find_target_offsets_tool.jsonl
├── env_response/
│   ├── count_correctness_env.jsonl
│   ├── count_frequency_env.jsonl
│   ├── find_round_largest_value_env.jsonl
│   └── weighted_summation_env.jsonl
└── final_guess/
    └── intersection.jsonl
```

Concise 设置（`ki-c`、`kf-c`）各抽 100 条：

| Task | 官方数量 | 抽取数量 |
|---|---:|---:|
| `count_frequency_tool` | 25 | 13 |
| `find_duplicates_tool` | 25 | 13 |
| `find_target_offsets_tool` | 25 | 12 |
| `count_correctness_env` | 25 | 12 |
| `count_frequency_env` | 23 | 12 |
| `find_round_largest_value_env` | 12 | 6 |
| `weighted_summation_env` | 15 | 7 |
| `intersection` | 50 | 25 |
| **合计** | **200** | **100** |

Verbose 设置（`ki-v`、`kf-v`）各抽 100 条：

| Task | 官方数量 | 抽取数量 |
|---|---:|---:|
| `count_frequency_tool` | 25 | 13 |
| `find_duplicates_tool` | 25 | 13 |
| `find_target_offsets_tool` | 25 | 12 |
| `count_correctness_env` | 25 | 12 |
| `count_frequency_env` | 13 | 7 |
| `find_round_largest_value_env` | 20 | 10 |
| `weighted_summation_env` | 17 | 8 |
| `intersection` | 50 | 25 |
| **合计** | **200** | **100** |

## KI/KF 配对规则

Knowledge-Free 数据是对应 Knowledge-Intensive 轨迹的符号化版本。官方数据中，同一 C/V、同一任务文件下的 KI 与 KF 行数一致，`sample_id` 和源文件行号一一对应；部分任务的 `id` 会因真实实体被替换为抽象实体而变化，因此不能只用 `id` 配对。

抽样按以下顺序执行：

1. 在相同 C/V 和 task 内用 `sample_id` 建立 KI/KF 候选对。
2. 验证 KI 与 KF 的 `sample_id` 集合完全一致。
3. 为每个底层样本计算稳定排序键：

   ```text
   selection_key = sha256(
       "20260709|AgentLongBench|512K|<c-or-v>|<task_slug>|<sample_id-json>"
   )
   ```

4. 按 `selection_key` 排序，取该任务配额要求的前 N 对。
5. 同时写出每一对的 KI 和 KF 行，从而得到 C/V 各 100 个底层样本、总计 200 个底层配对和 400 条数据。

这种做法保证 KI/KF 对比中的底层轨迹与任务位置相同，差异主要来自实体是否被符号化，而不是来自随机抽到了不同问题。

## 文件说明

| 文件 | 说明 |
|---|---|
| `samples.jsonl` | 400 条完整实验数据；每行保留官方字段并加入 setting、任务、来源与配对元数据 |
| `manifest.jsonl` | 不含长历史正文的轻量清单，记录配对 ID、源路径、行号、哈希与字符统计 |
| `selection_summary.json` | 数据来源、配额、最终分布、校验结果及主要文件 SHA256 |
| `SHA256SUMS.txt` | 本目录核心文件的完整性校验值 |
| `build_dataset.py` | 可重复生成本目录数据的脚本 |

`samples.jsonl` 没有额外保存一个重复的 `raw.messages`，避免将超长历史复制两遍。官方字段仍在每行顶层完整保留，已有 AgentLongBench worker 在缺少嵌套 `raw` 时可直接读取顶层 `messages/question/answer`。

每行新增的关键字段包括：

- `stable_sample_id`：该 setting 下样本的唯一稳定 ID；
- `pair_id`：同一底层 KI/KF 样本共享的配对 ID；
- `setting`、`knowledge_setting`、`response_style`；
- `length_bucket`、`target_length`、`actual_length`，均为 `512K`；
- `task_type`、`task_slug`、`task_category`；
- `source_path`、`source_line_index`、`source_revision`；
- `selection_seed`、`selection_key` 和任务内抽样排名；
- `quota_fallback=false`，表示没有使用任何回填。

## 复现方法

如果机器已经有官方压缩包：

```bash
python Dataset/build_dataset.py \
  --archive /path/to/benchmark.tar.gz
```

如果不传 `--archive`，脚本会通过 `huggingface_hub` 按固定 revision 下载或复用缓存：

```bash
python Dataset/build_dataset.py
```

脚本会覆盖生成 `samples.jsonl`、`manifest.jsonl`、`selection_summary.json` 和 `SHA256SUMS.txt`，并强制校验：

- 总行数为 400；
- 四个 setting 各 100 条；
- `stable_sample_id` 全部唯一；
- 共有 200 个 `pair_id`，每个恰好包含一条 KI 和一条 KF；
- 每个 setting 的八类任务数量与上述配额完全一致；
- 不存在 quota fallback。

## 实验使用注意

这些是官方标称 512K 桶的完整原始样本，不是已经切好的 256K 输入块。后续两层压缩实验应使用目标模型的实际 tokenizer，在完整 rollout round 边界上设置两个切点、形成三个 chunk，并在请求前再次用服务端 `/tokenize` 校验每个压缩 prompt 的真实 token 数。

本目录中的长 JSONL 文件体积较大；如需提交到远程 Git 仓库，应使用 Git LFS 或仅版本化脚本、README、manifest 和摘要，不要直接通过普通 Git 提交大文件。
