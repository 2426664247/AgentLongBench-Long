# normal100 Sliding Window（32K 总 Prompt）结果

这是一组不使用 compact、也不使用 RAG 的 AgentLongBench 512K 基线；固定分母是与同目录 CompactOnly、Compact+RAG 一致的 100 条 `normal100` 样本。

## 已验证设置

- 实际推理权重：Qwen3.6-27B `Q8_0` GGUF；服务 API alias 为 `qwen3.6-27b-fp8`。
- llama.cpp context：262,144；MTP=4；thinking 开启；server-side reasoning budget=10,000。
- 窗口预算：完整最终 prompt 不超过 32,768 Qwen/llama tokens，不是“仅历史为 32K”。
- 选窗：从最新历史向前扩展，优先完整 message 边界；必要时才在首条 message 内二分字符位置。唯一计数准则为 llama.cpp `/tokenize`。
- 最终 prompt 不含任何 compact summary 或 retrieval。

## 结果

`summary/evaluation_report.json` 的固定 100 条分母结果：平均得分 **25.00%**，Exact 正确率 **25/100（25.00%）**，100/100 回答自然完成（`stop`），无 answer failure。

窗口的完整 prompt token 数均值为 32,767.99（中位数和 P90 都为 32,768）；回答 TTFT 均值 39.16 秒，完整 request 时长均值 106.60 秒。

`summary/validation_report.json` 已验证 100 条 answer/eval 的 stable-ID 集合与配置/provenance，状态为 `passed=true`。

## 内容

- `answers/sliding_window.answers.jsonl`：100 条最终答案及 usage、TTFT、总时长。
- `eval/sliding_window.eval.jsonl`：逐样本本地评测。
- `checkpoints/`：每条原始历史哈希、窗口起点、后缀哈希、精确 prompt token 数及回答 provenance。
- `manifests/sliding_window.manifest.jsonl`、`status/events.jsonl`：运行和断点事件。
- `summary/`：运行配置、评测汇总和验证报告。

原始 normal100 数据不在本目录重复存储；复现实验时使用相邻 `../compact_only_normal100/data/compact_only_normal100.jsonl`，并参照 [`script/slidingWindow/README.md`](../../../script/slidingWindow/README.md)。
