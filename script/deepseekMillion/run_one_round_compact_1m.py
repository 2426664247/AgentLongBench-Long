#!/usr/bin/env python3
"""DeepSeek 1M one-round no-question Codex compaction runner."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPACT_ONLY_DIR = REPO_ROOT / "script" / "compactOnly"
OFFICIAL_TOKENIZER_SNAPSHOT = Path(
    r"C:\Users\Scott\.cache\huggingface\hub\models--deepseek-ai--DeepSeek-V4-Pro\snapshots\b5968e9190ef611bbf34a7229255be88a0e937c1"
)
OFFICIAL_TOKENIZER_LABEL = "huggingface:deepseek-ai/DeepSeek-V4-Pro@b5968e9190ef611bbf34a7229255be88a0e937c1"
if str(COMPACT_ONLY_DIR) not in sys.path:
    sys.path.insert(0, str(COMPACT_ONLY_DIR))

import run_two_round_compact_only as runner  # noqa: E402


ONE_M_CONTEXT_WINDOW = 1_048_576

runner.__doc__ = __doc__
runner.DEFAULT_API_BASE = "https://api.deepseek.com/v1"
runner.DEFAULT_MODEL = "deepseek-v4-pro"
runner.DEFAULT_DATASET_PATH = str(REPO_ROOT / "DeepseekMillion" / "samples.jsonl")
runner.DEFAULT_OUTPUT_ROOT = str(REPO_ROOT / "results" / "deepseek_million_one_round_summary_tail_1m")
runner.DEFAULT_API_KEY_FILE = str(REPO_ROOT / "DeepseekMillion" / "config.txt")
runner.DEFAULT_TOKENIZER_PATH = str(OFFICIAL_TOKENIZER_SNAPSHOT)
runner.DEFAULT_TOKENIZER_LABEL = OFFICIAL_TOKENIZER_LABEL
runner.CONTEXT_WINDOW = ONE_M_CONTEXT_WINDOW
runner.SUMMARY_MAX_TOKENS = 25_000
runner.ANSWER_MAX_TOKENS = 30_000
runner.CONTEXT_SAFETY_MARGIN = 1_024
runner.API_TEMPLATE_TOKEN_OVERHEAD = 1_024
runner.COMPACTION_INPUT_LIMIT = (
    runner.CONTEXT_WINDOW
    - runner.SUMMARY_MAX_TOKENS
    - runner.CONTEXT_SAFETY_MARGIN
    - runner.API_TEMPLATE_TOKEN_OVERHEAD
)
runner.CARRY_TOKEN_LIMIT = 70_000
runner.COMPRESSION_ROUNDS = 1
runner.METHOD_NAME = "deepseek_1m_one_summary_plus_tail"
runner.SAMPLE_ORDER = "dataset_order"
runner.MATERIALIZE_SUMMARY_TAIL = True
runner.COMPACT_THINKING_BUDGET = None
runner.ANSWER_THINKING_BUDGET = None
runner.THINKING_BUDGET_ENFORCED_BY = None
runner.INPUT_MISS_PRICE_PER_MILLION_USD = 0.435
runner.INPUT_HIT_PRICE_PER_MILLION_USD = 0.003625
runner.OUTPUT_PRICE_PER_MILLION_USD = 0.87
runner.METHOD_CONFIG_EXTRA = {
    "api_provider": "deepseek_official_openai_compatible",
    "prompt_tokenizer": OFFICIAL_TOKENIZER_LABEL,
    "api_template_token_overhead": runner.API_TEMPLATE_TOKEN_OVERHEAD,
    "thinking_mode": "requested_without_separate_reasoning_budget",
    "output_artifact": "summary_plus_tail",
    "final_answer_stage": "not_run",
    "summary_tail_context_version": runner.SUMMARY_TAIL_CONTEXT_VERSION,
}


def select_samples(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(samples, 1))
    if args.question_id:
        wanted = set(args.question_id)
        return [
            (index, sample)
            for index, sample in indexed
            if runner.sample_id(sample) in wanted or str(sample.get("id")) in wanted
        ]
    start = max(0, args.start_index - 1)
    selected = indexed[start:]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def self_test() -> None:
    sample = {
        "stable_sample_id": "deepseek-1m-self-test",
        "setting": "ki-c",
        "question_type": runner.FIND_DUPLICATES_TOOL,
        "question": "Does the target appear in both lists?",
        "messages": [{"role": "system", "content": "skip"}, {"role": "user", "content": "hello"}],
        "answer": True,
    }
    history, ends = runner.render_history(sample)
    assert history == "[user]\nhello" and ends == [len(history)]
    prompt = runner.compaction_prompt(history)
    assert runner.CODEX_COMPACT_PROMPT in prompt and sample["question"] not in prompt
    assert runner.build_summary_tail_context("S1", "TAIL") == (
        "Checkpoint summary of earlier history:\nS1\n\n"
        "Uncompressed history outside the compaction window:\nTAIL"
    )
    assert runner.build_summary_tail_context("S1", "") == "Checkpoint summary of earlier history:\nS1"
    assert runner.CONTEXT_WINDOW == ONE_M_CONTEXT_WINDOW
    assert runner.COMPRESSION_ROUNDS == 1
    assert runner.COMPACTION_INPUT_LIMIT == 1_021_528
    assert runner.MATERIALIZE_SUMMARY_TAIL
    assert (
        runner.CONTEXT_WINDOW
        - runner.COMPACTION_INPUT_LIMIT
        - runner.CONTEXT_SAFETY_MARGIN
        - runner.API_TEMPLATE_TOKEN_OVERHEAD
        == runner.SUMMARY_MAX_TOKENS
    )
    config = runner.method_config()
    assert config["method"] == runner.METHOD_NAME
    assert config["context_window"] == ONE_M_CONTEXT_WINDOW
    assert config["compression_rounds"] == 1
    assert config["compaction_input_limit"] == 1_021_528
    assert config["api_template_token_overhead"] == 1_024
    assert config["prompt_tokenizer"] == OFFICIAL_TOKENIZER_LABEL
    assert config["output_artifact"] == "summary_plus_tail"
    assert config["final_answer_stage"] == "not_run"
    api_prompt_tokens = 1_022_452
    effective_prompt_tokens = max(
        runner.COMPACTION_INPUT_LIMIT + runner.API_TEMPLATE_TOKEN_OVERHEAD,
        api_prompt_tokens,
    )
    assert effective_prompt_tokens + runner.SUMMARY_MAX_TOKENS + runner.CONTEXT_SAFETY_MARGIN <= runner.CONTEXT_WINDOW
    selection_samples = [
        {"stable_sample_id": f"selection-{index}", "id": f"official-{index}"}
        for index in range(1, 5)
    ]
    selection_args = argparse.Namespace(question_id=[], start_index=1, limit=None)
    assert [index for index, _ in select_samples(selection_samples, selection_args)] == [1, 2, 3, 4]
    selection_args = argparse.Namespace(question_id=[], start_index=2, limit=2)
    assert [index for index, _ in select_samples(selection_samples, selection_args)] == [2, 3]
    selection_args = argparse.Namespace(question_id=["selection-2", "official-4"], start_index=1, limit=None)
    assert [index for index, _ in select_samples(selection_samples, selection_args)] == [2, 4]
    assert runner.SAMPLE_ORDER == "dataset_order"
    assert runner.resolve_api_key(argparse.Namespace(api_key_file=None, api_key=" token\r\n")) == "token"
    client = runner.ApiClient(
        runner.DEFAULT_API_BASE,
        runner.DEFAULT_MODEL,
        "EMPTY",
        timeout=1,
        max_call_sec=1,
        tokenizer_path=runner.DEFAULT_TOKENIZER_PATH,
        tokenizer_label=runner.DEFAULT_TOKENIZER_LABEL,
    )
    tokens, tokenizer = client.tokenize("DeepSeek tokenizer self-test")
    assert tokens > 0 and tokenizer == OFFICIAL_TOKENIZER_LABEL
    print("deepseek-million self-test: PASS")


runner.select_samples = select_samples
runner.self_test = self_test


if __name__ == "__main__":
    runner.main()
