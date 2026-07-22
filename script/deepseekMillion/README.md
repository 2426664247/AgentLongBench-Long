# DeepSeek Million One-Round Summary + Tail Runner

This entrypoint reuses `script/compactOnly/run_two_round_compact_only.py` with
DeepSeek 1M overrides.

Defaults:

- Dataset: `DeepseekMillion/samples.jsonl`
- Output root: `results/deepseek_million_one_round_summary_tail_1m`
- Model: `deepseek-v4-pro`
- Context window: `1,048,576` tokens
- Compression rounds: `1`
- Compaction input limit: `1,021,528` tokens
- Summary max tokens: `25,000`
- Sample order: dataset order, not reverse order
- API: official `https://api.deepseek.com/v1`, with the API key read from the
  gitignored `DeepseekMillion/config.txt`
- Prompt tokenizer: locally cached official `DeepSeek-V4-Pro` tokenizer

The compaction input limit is derived as:

```text
1,048,576 context - 25,000 summary budget - 1,024 safety margin - 1,024 official chat-template margin = 1,021,528
```

Each sample is rendered locally, token-preflighted with the official tokenizer,
and compacted once without the question. The runner does not request a final
answer. It materializes `contexts/summary_plus_tail.jsonl`, where each row
contains the summary, the uncompressed history outside the compaction window,
and their ordered `combined_context`. Checkpoints make the artifact resumable.

Commands:

```powershell
python script\deepseekMillion\run_one_round_compact_1m.py self-test

python script\deepseekMillion\run_one_round_compact_1m.py compact-only `
  --limit 1 `
  --continue-on-error

python script\deepseekMillion\run_one_round_compact_1m.py validate-compactions `
  --limit 1

python script\deepseekMillion\run_one_round_compact_1m.py report `
  --limit 50
```

`summary/batch_report.json` records compaction completion, materialized-context
coverage, provider usage, cache-hit tokens when returned, and the estimated API
cost using the recorded DeepSeek prices.
