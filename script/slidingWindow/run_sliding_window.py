#!/usr/bin/env python3
"""Run a 32K-total-prompt Sliding Window baseline for AgentLongBench normal100.

This runner deliberately has no compact or retrieval stage.  It uses the same
rendering, task instructions, API protocol, answer parser, and evaluator as
the CompactOnly run, but supplies only the largest suffix of raw history that
fits into the complete final prompt under the llama.cpp tokenizer.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


COMPACT_ONLY_DIR = Path(__file__).resolve().parents[1] / "compactOnly"
if str(COMPACT_ONLY_DIR) not in sys.path:
    sys.path.insert(0, str(COMPACT_ONLY_DIR))

from run_two_round_compact_only import (  # noqa: E402
    ANSWER_MAX_TOKENS,
    ANSWER_THINKING_BUDGET,
    CONTEXT_SAFETY_MARGIN,
    CONTEXT_WINDOW,
    DEFAULT_API_BASE,
    DEFAULT_MODEL,
    ApiClient,
    ExperimentError,
    append_jsonl,
    append_once,
    base_row,
    build_system_prompt,
    call_with_retries,
    canonical_json,
    cursor_location,
    evaluate_response,
    knowledge_history_labels,
    load_samples,
    now_iso,
    now_iso_ms,
    question_type,
    read_jsonl,
    render_history,
    sample_id,
    seconds_since,
    sha256_text,
    write_json_atomic,
)


METHOD_NAME = "sliding_window_recent_history_qwen_total_prompt"
WINDOW_PROMPT_TOKENS = 32_768
SAMPLE_ORDER = "ascending_dataset_order"
TIMING_SCHEMA_VERSION = 1


def output_paths(root: Path) -> dict[str, Path]:
    return {
        "events": root / "status" / "events.jsonl",
        "terminal": root / "status" / "terminal.jsonl",
        "batch_failures": root / "status" / "batch_failures.json",
        "answers": root / "answers" / "sliding_window.answers.jsonl",
        "eval": root / "eval" / "sliding_window.eval.jsonl",
        "checkpoints": root / "checkpoints",
        "manifest": root / "manifests" / "sliding_window.manifest.jsonl",
        "validation": root / "summary" / "validation_report.json",
        "report": root / "summary" / "evaluation_report.json",
        "run_config": root / "summary" / "run_config.json",
    }


def method_config(window_prompt_tokens: int) -> dict[str, Any]:
    return {
        "method": METHOD_NAME,
        "context_window": CONTEXT_WINDOW,
        "window_prompt_tokens": window_prompt_tokens,
        "window_budget_scope": "complete_final_prompt",
        "window_selection": "largest_recent_history_suffix; message_boundary_then_char_binary",
        "window_tokenizer": "llama.cpp:/tokenize",
        "answer_max_tokens": ANSWER_MAX_TOKENS,
        "context_safety_margin": CONTEXT_SAFETY_MARGIN,
        "final_answer_thinking_budget_tokens": ANSWER_THINKING_BUDGET,
        "prompt_contains_compact": False,
        "prompt_contains_retrieval": False,
        "sample_order": SAMPLE_ORDER,
    }


def config_sha256(window_prompt_tokens: int) -> str:
    return sha256_text(canonical_json(method_config(window_prompt_tokens)))


def sliding_instruction(sample: dict[str, Any]) -> str:
    """Keep the CompactOnly task instruction but make truncation explicit."""
    _, history_label = knowledge_history_labels(sample)
    original = build_system_prompt(question_type(sample), history_label)
    replacements = (
        ("Full conversation history", "A recent conversation-history window"),
        ("The full conversation history", "The available recent conversation-history window"),
        ("Full history messages", "Recent history messages"),
        ("The full history messages", "The available recent history messages"),
        ("The full ", "The available recent "),
    )
    for before, after in replacements:
        original = original.replace(before, after)
    return original


def final_prompt(sample: dict[str, Any], history_suffix: str) -> str:
    return (
        f"{sliding_instruction(sample)}\n\n"
        "Most recent conversation-history window (earlier history is unavailable):\n"
        f"{history_suffix}\n\n"
        f"Question:\n{str(sample.get('question') or '')}\n\n"
        "Do not explain and do not repeat the supplied history.\n\n"
        "Answer:"
    )


def message_starts(message_ends: list[int], total_chars: int) -> list[int]:
    starts = [0]
    starts.extend(min(total_chars, end + 2) for end in message_ends[:-1])
    return sorted(set(starts))


def select_history_suffix(
    sample: dict[str, Any],
    history: str,
    message_ends: list[int],
    client: ApiClient,
    window_prompt_tokens: int,
) -> tuple[int, int, dict[str, Any]]:
    """Find the longest raw-history suffix whose complete prompt fits the window."""
    started = time.perf_counter()
    tokenize_sec = 0.0
    tokenize_calls = 0
    probes: list[dict[str, Any]] = []

    def count_prompt(start: int, kind: str) -> int:
        nonlocal tokenize_sec, tokenize_calls
        prompt = final_prompt(sample, history[start:])
        one_started = time.perf_counter()
        tokens, _ = client.tokenize(prompt)
        elapsed = seconds_since(one_started)
        tokenize_calls += 1
        tokenize_sec += elapsed
        probes.append({"kind": kind, "start_char": start, "prompt_tokens": tokens})
        return tokens

    empty_tokens = count_prompt(len(history), "empty_history")
    if empty_tokens > window_prompt_tokens:
        raise ExperimentError(
            f"Fixed prompt overhead={empty_tokens} exceeds window={window_prompt_tokens}"
        )

    starts = message_starts(message_ends, len(history))
    lo, hi = 0, len(starts) - 1
    best_index = len(starts) - 1
    best_tokens = empty_tokens
    while lo <= hi:
        mid = (lo + hi) // 2
        start = starts[mid]
        tokens = count_prompt(start, "message_boundary")
        if tokens <= window_prompt_tokens:
            best_index, best_tokens = mid, tokens
            hi = mid - 1
        else:
            lo = mid + 1

    best_start = starts[best_index]
    if best_start > 0 and best_index > 0:
        earlier_start = starts[best_index - 1]
        char_lo, char_hi = earlier_start, best_start
        while char_lo < char_hi:
            mid = (char_lo + char_hi) // 2
            tokens = count_prompt(mid, "char_binary")
            if tokens <= window_prompt_tokens:
                char_hi = mid
                best_tokens = tokens
            else:
                char_lo = mid + 1
        best_start = char_lo
        best_tokens = count_prompt(best_start, "final")
    elif best_start == 0:
        best_tokens = count_prompt(0, "final")
    else:
        best_tokens = count_prompt(best_start, "final")

    if best_tokens > window_prompt_tokens:
        raise ExperimentError(
            f"Window selection overflow prompt={best_tokens} limit={window_prompt_tokens}"
        )
    return best_start, best_tokens, {
        "selection_total_sec": seconds_since(started),
        "tokenize_sec": tokenize_sec,
        "tokenize_call_count": tokenize_calls,
        "message_boundary_probe_count": sum(p["kind"] == "message_boundary" for p in probes),
        "char_binary_probe_count": sum(p["kind"] == "char_binary" for p in probes),
        "empty_prompt_tokens": empty_tokens,
        "probes": probes,
    }


def checkpoint_path(root: Path, stable_id: str) -> Path:
    return output_paths(root)["checkpoints"] / f"{stable_id}.json"


def write_run_config(root: Path, args: argparse.Namespace, sample_count: int) -> None:
    path = output_paths(root)["run_config"]
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    config = method_config(args.window_prompt_tokens)
    write_json_atomic(
        path,
        {
            **existing,
            **config,
            "method_config_sha256": config_sha256(args.window_prompt_tokens),
            "last_command": args.command,
            "model": args.model,
            "api_base": args.api_base,
            "dataset_path": str(Path(args.dataset_path).resolve()),
            "sample_count": sample_count,
            "enable_thinking": not args.disable_thinking,
            "thinking_budget_tokens": ANSWER_THINKING_BUDGET if not args.disable_thinking else 0,
            "thinking_budget_enforced_by": "llama-server:--reasoning-budget",
            "timing_schema_version": TIMING_SCHEMA_VERSION,
            "started_at": existing.get("started_at") or now_iso(),
            "updated_at": now_iso(),
        },
    )


def checkpoint_is_reusable(
    state: dict[str, Any], sample: dict[str, Any], history: str, args: argparse.Namespace
) -> bool:
    final = state.get("final") or {}
    return bool(
        final.get("answer")
        and final.get("answer_finish_reason") != "length"
        and state.get("method") == METHOD_NAME
        and state.get("method_config_sha256") == config_sha256(args.window_prompt_tokens)
        and state.get("history_sha256") == sha256_text(history)
        and state.get("stable_sample_id") == sample_id(sample)
        and final.get("thinking_enabled") == (not args.disable_thinking)
        and final.get("thinking_budget_tokens")
        == (ANSWER_THINKING_BUDGET if not args.disable_thinking else 0)
    )


def restore_rows_from_checkpoint(root: Path, state: dict[str, Any]) -> None:
    paths = output_paths(root)
    final = state["final"]
    base = {key: value for key, value in state.items() if key in {
        "stable_sample_id", "dataset_index", "total", "official_id", "sample_id", "setting",
        "question_type", "task_type", "source_path", "source_line_index", "length_bucket",
    }}
    answer = {**base, **{key: value for key, value in final.items() if key not in {"evaluation", "reasoning"}}}
    append_once(paths["answers"], answer, ("stable_sample_id",))
    append_once(paths["eval"], {**base, **final["evaluation"]}, ("stable_sample_id",))
    append_once(
        paths["manifest"],
        {
            **base,
            "method": METHOD_NAME,
            "history_sha256": state["history_sha256"],
            "prompt_sha256": final["prompt_sha256"],
            "window_start_char": final["window_start_char"],
            "window_history_sha256": final["window_history_sha256"],
            "prompt_tokens": final["prompt_tokens"],
        },
        ("stable_sample_id",),
    )


def process_sample(
    sample: dict[str, Any], dataset_index: int, total: int, root: Path, client: ApiClient, args: argparse.Namespace
) -> bool:
    paths = output_paths(root)
    sid = sample_id(sample)
    history, ends = render_history(sample)
    path = checkpoint_path(root, sid)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if checkpoint_is_reusable(existing, sample, history, args):
            restore_rows_from_checkpoint(root, existing)
            print(f"[resume] {dataset_index}/{total} sid={sid}", flush=True)
            return True

    base = base_row(sample, dataset_index, total)
    append_jsonl(paths["events"], {**base, "status": "sample_started", "time": now_iso()})
    start_char, prompt_tokens, selection_timing = select_history_suffix(
        sample, history, ends, client, args.window_prompt_tokens
    )
    suffix = history[start_char:]
    prompt = final_prompt(sample, suffix)
    actual_tokens, prompt_tokenizer = client.tokenize(prompt)
    if actual_tokens != prompt_tokens:
        raise ExperimentError(
            f"Tokenizer instability during final check selected={prompt_tokens} actual={actual_tokens}"
        )
    if actual_tokens > args.window_prompt_tokens:
        raise ExperimentError(f"prompt={actual_tokens} exceeds window={args.window_prompt_tokens}")
    if actual_tokens + ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN > CONTEXT_WINDOW:
        raise ExperimentError("context safety budget exceeded")

    history_suffix_tokens, _ = client.tokenize(suffix)
    location = cursor_location(start_char, ends, len(history))
    print(
        f"[answer] {dataset_index}/{total} sid={sid} prompt={actual_tokens} "
        f"history_suffix_tokens={history_suffix_tokens}",
        flush=True,
    )
    workflow_started = time.perf_counter()
    result = call_with_retries(
        client, prompt, ANSWER_MAX_TOKENS, not args.disable_thinking, args.attempts
    )
    evaluation = evaluate_response(sample, str(result["content"]))
    final = {
        "prompt_mode": "recent_history_window_plus_question",
        "prompt_tokens": actual_tokens,
        "prompt_tokenizer": prompt_tokenizer,
        "prompt_sha256": sha256_text(prompt),
        "history_sha256": sha256_text(history),
        "history_chars": len(history),
        "window_start_char": start_char,
        "window_start_location": location,
        "window_history_chars": len(suffix),
        "window_history_tokens": history_suffix_tokens,
        "window_history_sha256": sha256_text(suffix),
        "window_limit_tokens": args.window_prompt_tokens,
        "answer_max_tokens_requested": ANSWER_MAX_TOKENS,
        "context_safety_margin": CONTEXT_SAFETY_MARGIN,
        "thinking_enabled": not args.disable_thinking,
        "thinking_budget_tokens": ANSWER_THINKING_BUDGET if not args.disable_thinking else 0,
        "thinking_budget_enforced_by": "llama-server:--reasoning-budget",
        "answer": str(result["content"]),
        "reasoning": result.get("reasoning") if args.save_reasoning else None,
        "answer_finish_reason": result.get("finish_reason"),
        "answer_usage": result.get("usage"),
        "answer_timing": result.get("timing"),
        "answer_retry_timing": result.get("retry_timing"),
        "window_selection_timing": selection_timing,
        "answer_workflow_total_sec": seconds_since(workflow_started),
        "evaluation": evaluation,
        "answered_at": now_iso(),
    }
    state = {
        **base,
        "method": METHOD_NAME,
        "method_config_sha256": config_sha256(args.window_prompt_tokens),
        "history_sha256": sha256_text(history),
        "history_chars": len(history),
        "final": final,
        "updated_at": now_iso(),
    }
    write_json_atomic(path, state)
    restore_rows_from_checkpoint(root, state)
    append_jsonl(paths["events"], {**base, "status": "answered", "time": now_iso()})
    return False


def expected_samples(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(samples, 1))
    wanted = {value for value in args.question_id if value}
    if wanted:
        indexed = [
            (index, sample)
            for index, sample in indexed
            if sample_id(sample) in wanted or str(sample.get("id") or "") in wanted
        ]
    else:
        indexed = indexed[max(args.start_index - 1, 0) :]
        if args.limit is not None:
            indexed = indexed[: args.limit]
    if not indexed:
        raise ExperimentError("No samples selected")
    return indexed


def unique_by_id(rows: list[dict[str, Any]], label: str) -> tuple[dict[str, dict[str, Any]], list[str]]:
    mapped: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for row in rows:
        sid = str(row.get("stable_sample_id") or "")
        if not sid:
            errors.append(f"{label}: row without stable_sample_id")
        elif sid in mapped:
            errors.append(f"{label}: duplicate stable_sample_id={sid}")
        else:
            mapped[sid] = row
    return mapped, errors


def validate(samples: list[dict[str, Any]], root: Path, args: argparse.Namespace) -> dict[str, Any]:
    selected = expected_samples(samples, args)
    expected = {sample_id(sample) for _, sample in selected}
    paths = output_paths(root)
    answers, errors = unique_by_id(read_jsonl(paths["answers"]), "answers")
    evals, eval_errors = unique_by_id(read_jsonl(paths["eval"]), "eval")
    errors.extend(eval_errors)
    answer_ids = set(answers)
    eval_ids = set(evals)
    if answer_ids != expected:
        errors.append(
            f"answer ID mismatch missing={len(expected - answer_ids)} unexpected={len(answer_ids - expected)}"
        )
    if eval_ids != expected:
        errors.append(f"eval ID mismatch missing={len(expected - eval_ids)} unexpected={len(eval_ids - expected)}")
    for dataset_index, sample in selected:
        sid = sample_id(sample)
        history, _ = render_history(sample)
        path = checkpoint_path(root, sid)
        if not path.exists():
            errors.append(f"{sid}: missing checkpoint")
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        final = state.get("final") or {}
        if state.get("method") != METHOD_NAME:
            errors.append(f"{sid}: method mismatch")
        if state.get("method_config_sha256") != config_sha256(args.window_prompt_tokens):
            errors.append(f"{sid}: config mismatch")
        if state.get("history_sha256") != sha256_text(history):
            errors.append(f"{sid}: history hash mismatch")
        if final.get("prompt_mode") != "recent_history_window_plus_question":
            errors.append(f"{sid}: prompt mode mismatch")
        if int(final.get("prompt_tokens") or 0) > args.window_prompt_tokens:
            errors.append(f"{sid}: prompt window overflow")
        if int(final.get("prompt_tokens") or 0) + ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN > CONTEXT_WINDOW:
            errors.append(f"{sid}: context safety overflow")
        start = int(final.get("window_start_char") or -1)
        if start < 0 or start > len(history):
            errors.append(f"{sid}: window start invalid")
        elif final.get("window_history_sha256") != sha256_text(history[start:]):
            errors.append(f"{sid}: window suffix hash mismatch")
        if final.get("thinking_enabled") is not (not args.disable_thinking):
            errors.append(f"{sid}: thinking setting mismatch")
        if final.get("thinking_budget_tokens") != (ANSWER_THINKING_BUDGET if not args.disable_thinking else 0):
            errors.append(f"{sid}: thinking budget mismatch")
        if not final.get("answer") or final.get("answer_finish_reason") == "length":
            errors.append(f"{sid}: invalid final answer")
        if sid in answers and answers[sid].get("prompt_sha256") != final.get("prompt_sha256"):
            errors.append(f"{sid}: answer/checkpoint prompt mismatch")
        if sid in evals and evals[sid].get("score") != final.get("evaluation", {}).get("score"):
            errors.append(f"{sid}: eval/checkpoint score mismatch")
    report = {
        "method": METHOD_NAME,
        "expected": len(expected),
        "answers": len(answer_ids),
        "evaluations": len(eval_ids),
        "checked": len(selected),
        "passed": not errors,
        "failures": errors,
        "validated_at": now_iso(),
    }
    write_json_atomic(paths["validation"], report)
    return report


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    ordered = sorted(values)
    p90_index = max(0, math.ceil(len(ordered) * 0.9) - 1)
    return {
        "n": len(ordered),
        "mean": round(statistics.mean(ordered), 4),
        "median": round(statistics.median(ordered), 4),
        "p90": round(ordered[p90_index], 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def summarize(samples: list[dict[str, Any]], root: Path, args: argparse.Namespace) -> dict[str, Any]:
    selected = expected_samples(samples, args)
    expected = {sample_id(sample): sample for _, sample in selected}
    paths = output_paths(root)
    answers, _ = unique_by_id(read_jsonl(paths["answers"]), "answers")
    evals, _ = unique_by_id(read_jsonl(paths["eval"]), "eval")
    terminals, _ = unique_by_id(read_jsonl(paths["terminal"]), "terminal")
    by_type: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    exact_correct = 0
    failed: list[str] = []
    answer_ttft: list[float] = []
    answer_total: list[float] = []
    window_prompt: list[float] = []
    window_history: list[float] = []
    for sid, sample in expected.items():
        qtype = question_type(sample)
        evaluation = evals.get(sid)
        score = float(evaluation.get("score") or 0.0) if evaluation else 0.0
        all_scores.append(score)
        by_type[qtype].append(score)
        exact_correct += int(score == 1.0)
        if not evaluation:
            failed.append(sid)
        answer = answers.get(sid) or {}
        timing = answer.get("answer_timing") or {}
        if isinstance(timing.get("ttft_sec"), (int, float)):
            answer_ttft.append(float(timing["ttft_sec"]))
        if isinstance(timing.get("total_sec"), (int, float)):
            answer_total.append(float(timing["total_sec"]))
        if isinstance(answer.get("prompt_tokens"), (int, float)):
            window_prompt.append(float(answer["prompt_tokens"]))
        if isinstance(answer.get("window_history_tokens"), (int, float)):
            window_history.append(float(answer["window_history_tokens"]))
    report = {
        "expected_samples": len(expected),
        "answered_samples": len(answers),
        "answer_failures": len(expected) - len(answers),
        "mean_score_end_to_end": round(statistics.mean(all_scores), 4) if all_scores else 0.0,
        "exact_accuracy_end_to_end": round(exact_correct / len(expected), 4) if expected else 0.0,
        "by_task_type": {
            qtype: {
                "expected": len(values),
                "answered": sum(1 for sid, sample in expected.items() if question_type(sample) == qtype and sid in answers),
                "exact_correct": sum(score == 1.0 for score in values),
                "mean_score_end_to_end": round(statistics.mean(values), 4),
                "exact_accuracy_end_to_end": round(sum(score == 1.0 for score in values) / len(values), 4),
            }
            for qtype, values in sorted(by_type.items())
        },
        "window": {
            "scope": "complete_final_prompt",
            "limit_tokens": args.window_prompt_tokens,
            "prompt_tokens": distribution(window_prompt),
            "history_tokens": distribution(window_history),
        },
        "timing_seconds": {
            "answer_ttft": distribution(answer_ttft),
            "answer_request_total": distribution(answer_total),
        },
        "answer_thinking_budget_tokens": [ANSWER_THINKING_BUDGET] if not args.disable_thinking else [0],
        "answer_finish_reasons": dict(Counter(str(row.get("answer_finish_reason")) for row in answers.values())),
        "failed_sample_ids": sorted(set(failed) | (set(terminals) & set(expected))),
        "summarized_at": now_iso(),
    }
    write_json_atomic(paths["report"], report)
    return report


def self_test() -> None:
    sample = {
        "stable_sample_id": "self-test",
        "setting": "ki-c",
        "question_type": "Find Duplicates(Tool)",
        "question": "Does the target appear in both lists?",
        "messages": [{"role": "system", "content": "skip"}, {"role": "user", "content": "hello"}],
        "answer": True,
    }
    history, ends = render_history(sample)
    assert history == "[user]\nhello"
    assert message_starts(ends, len(history)) == [0]
    prompt = final_prompt(sample, history)
    assert "Checkpoint summary" not in prompt and "Retrieved raw" not in prompt
    assert "earlier history is unavailable" in prompt
    assert sample["question"] in prompt
    assert evaluate_response(sample, "<answer>yes</answer>")["correct"]
    assert method_config(WINDOW_PROMPT_TOKENS)["window_budget_scope"] == "complete_final_prompt"
    print("self-test: PASS")


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--max-call-sec", type=int, default=7200)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--save-reasoning", action="store_true")
    parser.add_argument("--window-prompt-tokens", type=int, default=WINDOW_PROMPT_TOKENS)
    parser.add_argument("--start-index", type=int, default=1, help="1-based ascending dataset offset")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question-id", action="append", default=[])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    for command in ("smoke", "run", "validate", "summarize"):
        add_common(subparsers.add_parser(command))
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    if args.window_prompt_tokens <= 0 or args.window_prompt_tokens > CONTEXT_WINDOW:
        raise ExperimentError("window-prompt-tokens must be in 1..CONTEXT_WINDOW")
    dataset_path = Path(args.dataset_path).resolve()
    root = Path(args.output_root).resolve()
    samples = load_samples(dataset_path)
    if args.command == "smoke":
        args.start_index, args.limit = 1, 1
    write_run_config(root, args, len(samples))
    if args.command == "validate":
        report = validate(samples, root, args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command == "summarize":
        print(json.dumps(summarize(samples, root, args), ensure_ascii=False, indent=2))
        return
    client = ApiClient(args.api_base, args.model, args.api_key, args.timeout_sec, args.max_call_sec)
    selected = expected_samples(samples, args)
    failures: list[dict[str, Any]] = []
    for dataset_index, sample in selected:
        try:
            process_sample(sample, dataset_index, len(samples), root, client, args)
        except Exception as exc:
            failure = {
                **base_row(sample, dataset_index, len(samples)),
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc)[:2000],
                "time": now_iso(),
            }
            append_jsonl(output_paths(root)["terminal"], failure)
            failures.append(failure)
            if not args.continue_on_error:
                raise
            print(f"[continue-on-error] sid={sample_id(sample)} {type(exc).__name__}: {exc}", flush=True)
    if failures:
        write_json_atomic(output_paths(root)["batch_failures"], {"failures": failures, "time": now_iso()})
    if args.command == "smoke":
        report = validate(samples, root, args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    elif failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
