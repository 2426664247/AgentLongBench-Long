# DeepSeek 1M / Qwen 50 条下游实验对比

## 实验范围

本结果包比较四种下游上下文构造方法，全部使用 DeepseekMillion 固定顺序的前 50 条
样本。样本均来自 AgentLongBench `1M` 桶的 `ki-c` 设置，数据集索引为 1 至 50。
四种方法使用完全相同且顺序一致的 50 个 `stable_sample_id`。

指标为严格的精确匹配准确率：仅当本地评测答案与参考答案完全一致时，样本才记为
正确。这里的结果来自 50 条样本，因此下文差异是描述性点估计，未进行统计显著性检验。

## DeepSeek 上游上下文构建

共享上游产物只通过官方 OpenAI 兼容接口调用一次 `deepseek-v4-pro` 得到。每条历史
的处理流程如下：

1. 渲染完整历史，并用本地缓存的官方 DeepSeek tokenizer 做预检。
2. 在 `1,048,576` token 上下文窗口内，截取满足 `1,021,528` token 压缩输入上限的
   历史前缀。
3. 发起一次启用 thinking、但不含问题的压缩请求，summary 输出上限为 25,000 tokens。
4. 物化为 `summary + 未压缩的剩余 tail`。此 summary-only 批次未执行 DeepSeek
   最终回答阶段。

上游压缩验证为 50/50 通过。下游结果目录保留原始历史、压缩前缀、summary、tail、
组合上下文和 cursor 的溯源哈希；上游原始数据及其 `summary_plus_tail.jsonl` 产物
有意不纳入本次提交。

## 共享 Qwen 服务配置

四种方法均调用同一个 llama.cpp 服务部署：

| 项目 | 配置 |
| --- | --- |
| 模型文件 | `Qwen3.6-27B-Q8_0.gguf` |
| 服务模型别名 | `qwen3.6-27b-fp8` |
| 上下文窗口 | 262,144 tokens |
| 回答最大输出 | 20,000 tokens |
| 推理预算 | 通过 `--reasoning-budget` 设置为 10,000 tokens |
| Prompt 计数 | 服务端 `/tokenize` 预检，另加 1,024-token 安全余量 |
| 检索 embedding | Jina `jina-embeddings-v2-small-en`，CUDA 运行，仅 RAG 变体使用 |

结果包记录的是 Qwen 请求用量和时延，并不代表下游模型的付费 API 用量。

## 方法定义

| 方法 | 最终上下文 | 检索配置 |
| --- | --- | --- |
| CompactOnly | DeepSeek summary + 原始 tail + 问题 | 无 |
| Compact+RAG T30 | DeepSeek summary + 原始 tail + 检索前缀块 + 问题 | `top_k=30`，`block_size=1024`，`overlap=128` |
| Sliding Window 32K | 完整原始历史中最大的最近后缀 + 问题 | 无；不使用 summary、tail 或检索 |
| Compact+RAG T960 | DeepSeek summary + 原始 tail + 检索前缀块 + 问题 | `top_k=960`，`block_size=32`，`overlap=8`，名义检索预算 30,720 tokens |

两种 RAG 方法的检索语料都严格限定为 DeepSeek 已压缩的历史前缀
`history[:compacted_cursor]`。检索先按相关度选择不重复的块，分数降序、分数相同时
按 chunk index；再按升序 `chunk_index` 将这些块写入最终 prompt。原始 tail 仍保留
在最终上下文中，但不参与检索。

Sliding Window 的 32,768-token 限制作用于完整最终 prompt。runner 先按消息边界选择，
再做字符级二分细化，以获得最大的最近历史后缀。payload 上限为 32,758 tokens；
llama.cpp 模板额外计入 10 tokens，因此每条样本的服务端 prompt 计数均为 32,768。

## 实验结果

| 方法 | 精确正确数 | 精确准确率 | 平均 prompt tokens | 平均 Qwen 请求时长 | 结束原因 |
| --- | ---: | ---: | ---: | ---: | --- |
| CompactOnly | 16 / 50 | 32.0% | 16,959 | 86.88 s | `stop` 50 / 50 |
| Compact+RAG T30 | 21 / 50 | 42.0% | 48,889 | 157.64 s | `stop` 50 / 50 |
| Sliding Window 32K | 10 / 50 | 20.0% | 32,758 | 122.91 s | `stop` 50 / 50 |
| Compact+RAG T960 | 22 / 50 | 44.0% | 87,618 | 227.28 s | `stop` 50 / 50 |

T960 是本次实验中观察到准确率最高的变体。相对 CompactOnly，T960 高 12 个百分点，
T30 高 10 个百分点；T960 相比 T30 高 2 个百分点，同时平均 prompt token 数约为其
1.79 倍，平均请求时长约为其 1.44 倍。由于两个 RAG 变体同时改变了块大小、overlap
和 `top_k`，该比较不能识别任意单一检索参数的因果影响。

在这个固定子集上，原始历史的 32K 最近窗口基线较低。这不表示最近窗口在所有任务上
都更差，只说明在这 50 个匹配样本、当前模型部署和既定 prompt 预算下的观察结果。

## 验证与产物

每个结果根均包含方法专属 manifest、50 个样本 checkpoint、preflight 记录、回答记录、
评测记录、运行配置和验证报告。两种 RAG 结果根还各包含 50 个 retrieval 记录。

| 结果根 | 验证结果 |
| --- | --- |
| `results/deepseek_million_qwen_q8_compact_only_50` | 通过：manifest、checkpoint、preflight、answer 和 evaluation 都含相同的 50 个 ID |
| `results/deepseek_million_qwen_q8_compact_rag_jina_t30_b1024_o128_50` | 通过：除上述产物外，还包含 50 条 retrieval 记录 |
| `results/deepseek_million_qwen_q8_sliding_window_32k_50` | 通过：manifest、checkpoint、preflight、answer 和 evaluation 都含相同的 50 个 ID |
| `results/deepseek_million_qwen_q8_compact_rag_jina_t960_b32_o8_50` | 通过：除上述产物外，还包含 50 条 retrieval 记录 |

四份 `summary/validation_report.json` 均报告 `passed: true`、零未解决终端失败，且 50 个
stable ID 及其顺序完全一致。已导出的产物足以在不提交完整源数据的前提下，审计报告的
回答、评测、prompt token 计数、检索选择和逐请求时延。

## 版本控制范围与密钥处理

本提交中的结果部分仅包含本总结和四个下游结果根。配套的 `.gitignore` 更新用于保护
本地生成数据和 `DeepseekMillion/config.txt`。提交排除了原始
`DeepseekMillion/samples.jsonl` 数据集、上游 summary-plus-tail 数据产物、模型文件和
临时传输归档。

`DeepseekMillion/config.txt` 已被显式忽略，未被暂存，是 DeepSeek API key 唯一应存放
的位置。对四个结果根及本总结进行密钥模式扫描后，未发现 API key、Bearer token 或
`sk-` 格式密钥。
