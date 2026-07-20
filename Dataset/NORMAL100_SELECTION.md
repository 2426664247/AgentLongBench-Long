# AgentLongBench 512K `normal100`：固定实验子集的选取与复现

本说明定义当前 CompactOnly、Compact+RAG 与 Sliding Window 共用的 100 条 `normal100`。它**不是**从官方数据按随机种子抽出的数据子集，而是从一次固定配置的 400 条 512K KI CompactOnly 正式运行中，按原始顺序取最早的 100 条“完全正常”的 compact 产物。因此，它用于后续方法的固定、可比较分母；不应表述为官方 400 条的均匀随机样本。

不在本目录再放 400 条母数据或 100 条正文。固定样本身份、原始索引和逐条哈希由已提交 manifest 锁定。

## 母集

- 官方来源：`ign1s/AgentLongBench`，revision `7c32c2520a777ea51e3a8dcf9d94d524523be12f`，文件 `benchmark.tar.gz`。
- 官方压缩包 SHA-256：`5414f8fc051ff0421cc7e8e09380b037ea1c4d6b0c6e8d5f94e87902aeb69d30`。
- 数据范围：只使用 512K、Knowledge-Intensive 的 `ki-c` 与 `ki-v`，各 200 条，合计 400 条；没有 KF，也没有对官方行做随机抽样、回填、截断或改写。
- 母集构造和固定顺序见 [README.md](README.md) 与 [build_dataset.py](build_dataset.py)：`ki-c` 在前、`ki-v` 在后；setting 内按固定任务顺序和官方行顺序。重建后的 `samples.jsonl` SHA-256 必须为 `7410fd021af8c45b66222e02e2700712622ee5c16436e223c71ed92bb9fd9824`。

## `normal100` 的精确定义

先以母集的固定顺序运行 400 条两轮无问题 Codex CompactOnly。正式来源运行固定为：Qwen3.6-27B Q8_0、262,144 context、MTP=4、两轮 compact、每轮完整输入上限 232,000、summary 上限 25,000、thinking 开启且 server reasoning budget=10,000；其方法配置 SHA-256 为 `7f4b70efe90873e0a65dd2ff90c23f915839f049bc3129175e9f89271c8ee86e`。

从 `dataset_index=1` 开始扫描，逐条满足以下条件才纳入；取**最早的 100 条**后停止：

1. S1、S2 均存在，`round_index` 正确，且两轮 `summary_finish_reason == "stop"`。
2. 两份可见 summary 均非空，且各自至少 64 Qwen tokens。
3. summary 不能仅是 `<answer>…</answer>`。
4. 两轮 compact 都必须记录 `question_seen=false` 与 `retrieval_seen=false`。
5. checkpoint 的 method/config、history/question 哈希、S1→S2 cursor 连续性、S2、tail 哈希/长度及 reusable compact state 均通过 provenance 校验。

扫描到原始索引 113 时，恰好得到 100 条通过项；范围内另有 13 条未通过。因而 `normal100` 的 100 条全部来自 `ki-c`，不是按 `ki-c`/`ki-v` 配额分层抽样。

### 固定选中的原始索引

```text
1, 2, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
24, 25, 26, 27, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 59, 60, 61, 62, 63,
64, 65, 66, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 83,
84, 85, 86, 87, 88, 89, 90, 91, 93, 94, 95, 96, 97, 98, 99, 100, 101,
103, 104, 105, 108, 109, 110, 111, 112, 113
```

范围内未通过的原始索引及理由：

| 原始索引 | 理由 |
| ---: | --- |
| 3、28 | S1 少于 64 tokens，且为纯 answer summary |
| 4、29、57、67、82、92、102、107 | 缺少 S2 |
| 7、32、106 | 缺少 S1、S2 和 checkpoint |

### 固定身份与完整性清单

规范清单是 [`../results/agentlongbench_512k_normal100/compact_only_normal100/manifest/selected_samples.jsonl`](../results/agentlongbench_512k_normal100/compact_only_normal100/manifest/selected_samples.jsonl)。每一行给出：`stable_sample_id`、`dataset_index`、官方 `id`、setting、题型、原始 sample 哈希、checkpoint 哈希、S1/S2 哈希和 tail 哈希。

- 行数：100；stable ID 唯一数：100。
- setting：`ki-c=100`、`ki-v=0`。
- 题型：Count Correctness (Env)=23、Count Frequency (Env)=10、Count Frequency (Tool)=22、Find Duplicates (Tool)=22、Find Target Offsets (Tool)=23。
- `selected_samples.jsonl` SHA-256：`95bfffd20907ec7396c60c616e3d9e16dba66a63f0a655452c37ec312c8ec083`。
- 选取过程记录：[`selection.json`](../results/agentlongbench_512k_normal100/compact_only_normal100/manifest/selection.json)，SHA-256 为 `5473e856d4798707211f6a218ce40a418e8783bb9fe309267686a362ed7d9917`。

## 两种复现方式

### A. 精确复用这 100 条身份（推荐）

先按本目录 README 从官方压缩包重建 400 条 `Dataset/samples.jsonl`，再用已提交的 canonical manifest 筛选。此方式不需要重跑 400 条 compact，也不会把 100 条正文提交回仓库。

```bash
python script/compactOnly/materialize_selection_manifest.py \
  --dataset-path Dataset/samples.jsonl \
  --selection-manifest results/agentlongbench_512k_normal100/compact_only_normal100/manifest/selected_samples.jsonl \
  --output-path /tmp/compact_only_normal100.jsonl
```

该脚本逐条验证 source-order index、`stable_sample_id` 和 `sample_sha256`；成功后输出 100 条 JSONL 的 SHA-256。规范产物中的 100 条 JSONL SHA-256 为 `1f53d9ff0e27f2a314a9f8350a646d3e8026403099b9d517d2b5367b3d640c18`。

### B. 复现“完全正常优先”的选择过程

先按 [`script/compactOnly/README.md`](../script/compactOnly/README.md) 以同一配置完成 400 条 `compact-only`，再执行：

```bash
python script/compactOnly/build_compact_only_subset.py \
  --dataset-path Dataset/samples.jsonl \
  --source-output-root /path/to/compact_only_256k_two_round_budget10k_formal400 \
  --destination-root /tmp/compact_only_normal100 \
  --count 100 --min-summary-tokens 64
```

这会重新执行上述质量门槛，并写出新的 subset/manifest；builder 不调用模型，也不会改动来源输出。由于该口径依赖生成出的 compact 状态，只有来源运行的 checkpoint 与摘要内容一致时，重建结果才会与本次固定清单逐 ID 一致。跨运行做方法比较时，应始终使用方式 A 的 canonical manifest，而不是重新选择一批“正常 100 条”。
