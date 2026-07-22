#!/usr/bin/env python3
"""32K complete-prompt Sliding Window baseline for DeepseekMillion's first 50 rows.

The DeepSeek summary-plus-tail artifact is used only to lock the exact source
sample set and validate provenance.  Qwen receives no summary or retrieval:
each final prompt contains the largest recent suffix of the original rendered
history whose complete prompt is no larger than 32,768 llama.cpp tokens.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve()
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import run_qwen_downstream_50 as downstream  # noqa: E402


compact = downstream.compact
ExperimentError = downstream.ExperimentError
METHOD_NAME = "deepseek_1m_raw_history_sliding_window_qwen_32k"
OUTPUT_DIRECTORY_NAME = "deepseek_million_qwen_q8_sliding_window_32k_50"
WINDOW_PROMPT_TOKENS = 32_768
# llama.cpp reports ten additional request-template tokens beyond /tokenize for
# this Qwen chat endpoint. Reserve them so the server-measured complete prompt
# remains within the 32K hard limit.
SERVER_PROMPT_TOKEN_OVERHEAD = 10
TOKENIZE_PROMPT_LIMIT = WINDOW_PROMPT_TOKENS - SERVER_PROMPT_TOKEN_OVERHEAD
CONTEXT_WINDOW = downstream.CONTEXT_WINDOW
ANSWER_MAX_TOKENS = downstream.ANSWER_MAX_TOKENS
CONTEXT_SAFETY_MARGIN = downstream.CONTEXT_SAFETY_MARGIN
DEFAULT_LIMIT = downstream.DEFAULT_LIMIT
DEFAULT_API_BASE = downstream.DEFAULT_API_BASE
DEFAULT_MODEL = downstream.DEFAULT_MODEL
DEFAULT_API_KEY = downstream.DEFAULT_API_KEY


def canonical_json(value: Any) -> str:
    return downstream.canonical_json(value)


def sha256_text(text: str) -> str:
    return downstream.sha256_text(text)


def write_json_atomic(path: Path, value: Any) -> None:
    downstream.write_json_atomic(path, value)


def read_jsonl_optional(path: Path) -> list[dict[str, Any]]:
    return downstream.read_jsonl(path) if path.is_file() else []


def append_once(path: Path, row: dict[str, Any]) -> None:
    downstream.append_once(path, row)


def output_paths(root: Path) -> dict[str, Path]:
    return {
        "checkpoints": root / "checkpoints",
        "answers": root / "answers" / "sliding_window.answers.jsonl",
        "eval": root / "eval" / "sliding_window.eval.jsonl",
        "manifest": root / "manifests" / "sliding_window.manifest.jsonl",
        "preflight": root / "preflight" / "sliding_window.jsonl",
        "run_config": root / "summary" / "run_config.json",
        "validation": root / "summary" / "validation_report.json",
        "batch_report": root / "summary" / "batch_report.json",
        "terminal": root / "status" / "terminal.jsonl",
        "batch_failures": root / "status" / "batch_failures.json",
    }


def method_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "method": METHOD_NAME,
        "source_context": "validated_deepseek_summary_tail_artifact_original_raw_history_only",
        "source_sample_count": DEFAULT_LIMIT,
        "summary_or_tail_in_final_prompt": False,
        "retrieval_in_final_prompt": False,
        "context_window": CONTEXT_WINDOW,
        "window_prompt_tokens": WINDOW_PROMPT_TOKENS,
        "tokenize_prompt_limit": TOKENIZE_PROMPT_LIMIT,
        "server_prompt_token_overhead": SERVER_PROMPT_TOKEN_OVERHEAD,
        "window_budget_scope": "complete_final_prompt; tokenize_payload_plus_llama_template",
        "window_selection": "largest_recent_history_suffix; message_boundary_then_char_binary",
        "prompt_tokenizer": "llama.cpp:/tokenize",
        "answer_max_tokens": ANSWER_MAX_TOKENS,
        "context_safety_margin": CONTEXT_SAFETY_MARGIN,
        "answer_thinking_enabled": True,
        "answer_thinking_budget_enforced_by": "llama-server:--reasoning-budget",
        "answer_thinking_budget_tokens": 10_000,
        "api_base": args.api_base,
        "model": args.model,
        "summary_tail_context_format": downstream.SUMMARY_TAIL_CONTEXT_FORMAT,
    }


def method_config_sha256(args: argparse.Namespace) -> str:
    return sha256_text(canonical_json(method_config(args)))


def base_row(context: dict[str, Any]) -> dict[str, Any]:
    return downstream.base_row(context, DEFAULT_LIMIT)


def provenance(context: dict[str, Any]) -> dict[str, Any]:
    return downstream.provenance(context)


def checkpoint_path(root: Path, stable_sample_id: str) -> Path:
    return output_paths(root)["checkpoints"] / f"{stable_sample_id}.json"


def write_run_config(root: Path, args: argparse.Namespace, inputs: list[dict[str, Any]]) -> None:
    paths = output_paths(root)
    payload = {
        **method_config(args),
        "method_config_sha256": method_config_sha256(args),
        "manifest_path": str(Path(args.manifest).resolve()),
        "summary_tail_path": str(Path(args.summary_tail).resolve()),
        "official_root": str(Path(args.official_root).resolve()),
        "expected_ids": [context["manifest"]["stable_sample_id"] for context in inputs],
        "generated_at": compact.now_iso(),
    }
    if paths["run_config"].is_file():
        existing = json.loads(paths["run_config"].read_text(encoding="utf-8"))
        if existing.get("method_config_sha256") != payload["method_config_sha256"]:
            raise ExperimentError(f"Output root has a different method config: {root}")
        if existing.get("expected_ids") != payload["expected_ids"]:
            raise ExperimentError(f"Output root has a different fixed sample set: {root}")
        return
    write_json_atomic(paths["run_config"], payload)


def sliding_instruction(sample: dict[str, Any]) -> str:
    _, history_label = compact.knowledge_history_labels(sample)
    original = compact.build_system_prompt(compact.question_type(sample), history_label)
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


def message_starts(message_ends: list[int], history_chars: int) -> list[int]:
    starts = [0, history_chars]
    starts.extend(min(history_chars, end + 2) for end in message_ends[:-1])
    return sorted(set(starts))


def select_history_suffix(
    context: dict[str, Any], client: compact.ApiClient
) -> tuple[int, int, dict[str, Any]]:
    """Find the smallest source offset whose server prompt fits 32K."""
    sample = context["sample"]
    history = context["history"]
    _, message_ends = compact.render_history(sample)
    started = time.perf_counter()
    started_at = compact.now_iso_ms()
    probes: list[dict[str, Any]] = []
    tokenize_sec = 0.0

    def count_prompt(start: int, kind: str) -> int:
        nonlocal tokenize_sec
        one_started = time.perf_counter()
        tokens, _ = client.tokenize(final_prompt(sample, history[start:]))
        elapsed = time.perf_counter() - one_started
        tokenize_sec += elapsed
        probes.append({"kind": kind, "start_char": start, "prompt_tokens": tokens})
        return tokens

    empty_tokens = count_prompt(len(history), "empty_history")
    if empty_tokens > TOKENIZE_PROMPT_LIMIT:
        raise ExperimentError(
            f"Fixed prompt overhead={empty_tokens} exceeds tokenize budget={TOKENIZE_PROMPT_LIMIT}"
        )

    starts = message_starts(message_ends, len(history))
    low, high = 0, len(starts) - 1
    best_index = high
    best_tokens = empty_tokens
    while low <= high:
        middle = (low + high) // 2
        start = starts[middle]
        tokens = count_prompt(start, "message_boundary")
        if tokens <= TOKENIZE_PROMPT_LIMIT:
            best_index, best_tokens = middle, tokens
            high = middle - 1
        else:
            low = middle + 1

    best_start = starts[best_index]
    if best_index > 0:
        char_low, char_high = starts[best_index - 1], best_start
        while char_low < char_high:
            middle = (char_low + char_high) // 2
            tokens = count_prompt(middle, "char_binary")
            if tokens <= TOKENIZE_PROMPT_LIMIT:
                char_high = middle
                best_tokens = tokens
            else:
                char_low = middle + 1
        best_start = char_low
    final_tokens = count_prompt(best_start, "final")
    if final_tokens > TOKENIZE_PROMPT_LIMIT:
        raise ExperimentError(
            f"Window selection overflow prompt={final_tokens} tokenize_limit={TOKENIZE_PROMPT_LIMIT}"
        )
    suffix = history[best_start:]
    timing = {
        "schema_version": 1,
        "started_at": started_at,
        "completed_at": compact.now_iso_ms(),
        "elapsed_sec": time.perf_counter() - started,
        "tokenize_sec": tokenize_sec,
        "tokenize_call_count": len(probes),
        "message_boundary_probe_count": sum(item["kind"] == "message_boundary" for item in probes),
        "char_binary_probe_count": sum(item["kind"] == "char_binary" for item in probes),
        "empty_prompt_tokens": empty_tokens,
        "probes": probes,
    }
    if best_tokens != final_tokens:
        best_tokens = final_tokens
    return best_start, best_tokens, {
        **timing,
        "window_history_chars": len(suffix),
        "window_history_sha256": sha256_text(suffix),
    }


def preflight_is_reusable(
    record: dict[str, Any], context: dict[str, Any], args: argparse.Namespace
) -> bool:
    history = context["history"]
    start = record.get("window_start_char")
    if not isinstance(start, int) or not 0 <= start <= len(history):
        return False
    suffix = history[start:]
    prompt = final_prompt(context["sample"], suffix)
    return bool(
        record.get("method") == METHOD_NAME
        and record.get("method_config_sha256") == method_config_sha256(args)
        and record.get("history_sha256") == sha256_text(history)
        and record.get("window_history_sha256") == sha256_text(suffix)
        and record.get("prompt_sha256") == sha256_text(prompt)
        and record.get("prompt_tokenizer") == "llama.cpp:/tokenize"
        and int(record.get("prompt_tokens") or 0) <= TOKENIZE_PROMPT_LIMIT
        and int(record.get("predicted_server_prompt_tokens") or 0)
        == int(record.get("prompt_tokens") or 0) + SERVER_PROMPT_TOKEN_OVERHEAD
        and int(record.get("predicted_server_prompt_tokens") or 0) <= WINDOW_PROMPT_TOKENS
        and bool(record.get("fits"))
    )


def prepare_preflight_record(
    context: dict[str, Any], client: compact.ApiClient, args: argparse.Namespace
) -> dict[str, Any]:
    start, prompt_tokens, timing = select_history_suffix(context, client)
    history = context["history"]
    suffix = history[start:]
    prompt = final_prompt(context["sample"], suffix)
    actual_tokens, tokenizer = client.tokenize(prompt)
    suffix_tokens, suffix_tokenizer = client.tokenize(suffix)
    if actual_tokens != prompt_tokens:
        raise ExperimentError(
            f"Tokenizer instability selected={prompt_tokens} actual={actual_tokens}"
        )
    predicted_server_prompt_tokens = actual_tokens + SERVER_PROMPT_TOKEN_OVERHEAD
    fits = predicted_server_prompt_tokens + ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN <= CONTEXT_WINDOW
    if actual_tokens > TOKENIZE_PROMPT_LIMIT or predicted_server_prompt_tokens > WINDOW_PROMPT_TOKENS or not fits:
        raise ExperimentError(
            "Prompt budget exceeded "
            f"tokenize={actual_tokens} tokenize_limit={TOKENIZE_PROMPT_LIMIT} "
            f"predicted_server={predicted_server_prompt_tokens} window={WINDOW_PROMPT_TOKENS}"
        )
    _, message_ends = compact.render_history(context["sample"])
    return {
        **base_row(context),
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(args),
        "history_sha256": sha256_text(history),
        "history_chars": len(history),
        "window_start_char": start,
        "window_start_location": compact.cursor_location(start, message_ends, len(history)),
        "window_history_chars": len(suffix),
        "window_history_sha256": sha256_text(suffix),
        "window_history_tokens": suffix_tokens,
        "window_history_tokenizer": suffix_tokenizer,
        "prompt_sha256": sha256_text(prompt),
        "prompt_tokens": actual_tokens,
        "prompt_tokenizer": tokenizer,
        "window_prompt_tokens": WINDOW_PROMPT_TOKENS,
        "tokenize_prompt_limit": TOKENIZE_PROMPT_LIMIT,
        "server_prompt_token_overhead": SERVER_PROMPT_TOKEN_OVERHEAD,
        "predicted_server_prompt_tokens": predicted_server_prompt_tokens,
        "answer_max_tokens": ANSWER_MAX_TOKENS,
        "context_safety_margin": CONTEXT_SAFETY_MARGIN,
        "context_window": CONTEXT_WINDOW,
        "fits": fits,
        "window_selection_timing": timing,
        **provenance(context),
    }


def preflight(
    root: Path,
    args: argparse.Namespace,
    inputs: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    paths = output_paths(root)
    existing: dict[str, dict[str, Any]] = {}
    for row in read_jsonl_optional(paths["preflight"]):
        sid = str(row.get("stable_sample_id") or "")
        if not sid or sid in existing:
            raise ExperimentError(f"Duplicate or missing preflight stable_sample_id: {sid}")
        existing[sid] = row
    client = downstream.make_client(args)
    selected = candidates or inputs
    records: list[dict[str, Any]] = []
    for context in selected:
        sid = str(context["manifest"]["stable_sample_id"])
        old = existing.get(sid)
        if old and preflight_is_reusable(old, context, args):
            records.append(old)
            continue
        record = prepare_preflight_record(context, client, args)
        append_once(paths["preflight"], record)
        records.append(record)
        print(
            f"[preflight] sid={sid} prompt={record['prompt_tokens']} "
            f"server={record['predicted_server_prompt_tokens']} "
            f"window_chars={record['window_history_chars']}",
            flush=True,
        )
    failures = [record["stable_sample_id"] for record in records if not record.get("fits")]
    report = {
        "method": METHOD_NAME,
        "expected_count": len(inputs),
        "requested_count": len(selected),
        "preflight_count": len(records),
        "max_prompt_tokens": max(int(record["prompt_tokens"]) for record in records),
        "failures": failures,
        "passed": not failures and len(records) == len(inputs),
        "generated_at": compact.now_iso(),
    }
    write_json_atomic(root / "summary" / "preflight_report.json", report)
    if failures:
        raise ExperimentError(f"Preflight context overflow for {len(failures)} samples")
    return report


def read_preflight(paths: dict[str, Path], stable_sample_id: str) -> dict[str, Any]:
    rows = read_jsonl_optional(paths["preflight"])
    matching = [row for row in rows if str(row.get("stable_sample_id")) == stable_sample_id]
    if len(matching) != 1:
        raise ExperimentError(f"Expected one preflight record for {stable_sample_id}, found {len(matching)}")
    return matching[0]


def checkpoint_is_reusable(
    checkpoint: dict[str, Any], context: dict[str, Any], args: argparse.Namespace
) -> bool:
    final = checkpoint.get("final") or {}
    history = context["history"]
    start = final.get("window_start_char")
    if not isinstance(start, int) or not 0 <= start <= len(history):
        return False
    suffix = history[start:]
    return bool(
        checkpoint.get("method") == METHOD_NAME
        and checkpoint.get("method_config_sha256") == method_config_sha256(args)
        and all(checkpoint.get(key) == value for key, value in provenance(context).items())
        and checkpoint.get("history_sha256") == sha256_text(history)
        and final.get("answer")
        and final.get("answer_finish_reason") == "stop"
        and final.get("answer_sha256") == sha256_text(str(final.get("answer")))
        and final.get("window_history_sha256") == sha256_text(suffix)
        and final.get("prompt_sha256") == sha256_text(final_prompt(context["sample"], suffix))
        and int(final.get("prompt_tokens") or 0) <= TOKENIZE_PROMPT_LIMIT
        and int(final.get("predicted_server_prompt_tokens") or 0)
        == int(final.get("prompt_tokens") or 0) + SERVER_PROMPT_TOKEN_OVERHEAD
        and int(final.get("server_prompt_tokens") or 0)
        == int(final.get("predicted_server_prompt_tokens") or 0)
        and int(final.get("server_prompt_tokens") or 0) <= WINDOW_PROMPT_TOKENS
        and final.get("thinking_enabled") is True
        and final.get("thinking_budget_tokens") == 10_000
    )


def materialize_rows(
    root: Path, context: dict[str, Any], checkpoint: dict[str, Any], args: argparse.Namespace
) -> None:
    if not checkpoint_is_reusable(checkpoint, context, args):
        raise ExperimentError(f"Checkpoint is not reusable for {checkpoint.get('stable_sample_id')}")
    paths = output_paths(root)
    final = checkpoint["final"]
    answer = str(final["answer"])
    evaluation = compact.evaluate_response(context["sample"], answer)
    answer_row = {**base_row(context), "method": METHOD_NAME, "answer": answer, **final}
    eval_row = {
        **base_row(context),
        "method": METHOD_NAME,
        **evaluation,
        "answer_sha256": final["answer_sha256"],
    }
    manifest_row = {
        **base_row(context),
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(args),
        "checkpoint_sha256": sha256_text(canonical_json(checkpoint)),
        "answer_sha256": final["answer_sha256"],
        "eval_score": evaluation["score"],
        "completed_at": final["completed_at"],
    }
    append_once(paths["answers"], answer_row)
    append_once(paths["eval"], eval_row)
    append_once(paths["manifest"], manifest_row)


def run_answers(
    root: Path,
    args: argparse.Namespace,
    inputs: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    paths = output_paths(root)
    client = downstream.make_client(args)
    selected = candidates or inputs
    completed = 0
    failures: list[dict[str, Any]] = []
    for context in selected:
        sid = str(context["manifest"]["stable_sample_id"])
        path = checkpoint_path(root, sid)
        if path.is_file():
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            if checkpoint_is_reusable(checkpoint, context, args):
                materialize_rows(root, context, checkpoint, args)
                completed += 1
                print(f"[resume] sid={sid}", flush=True)
                continue
        try:
            preflight_record = read_preflight(paths, sid)
            if not preflight_is_reusable(preflight_record, context, args):
                raise ExperimentError(f"Missing matching successful preflight for {sid}")
            start = int(preflight_record["window_start_char"])
            history = context["history"]
            suffix = history[start:]
            prompt = final_prompt(context["sample"], suffix)
            result = compact.call_with_retries(client, prompt, ANSWER_MAX_TOKENS, True, args.attempts)
            answer = str(result.get("content") or "")
            if not answer or result.get("finish_reason") != "stop":
                raise ExperimentError(
                    f"Invalid answer response for {sid}: finish_reason={result.get('finish_reason')}"
                )
            usage = result.get("usage")
            server_prompt_tokens = int(usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
            if server_prompt_tokens <= 0 or server_prompt_tokens > WINDOW_PROMPT_TOKENS:
                raise ExperimentError(
                    f"Server prompt budget exceeded or unavailable for {sid}: {server_prompt_tokens}"
                )
            final = {
                "prompt_mode": "recent_raw_history_window_plus_question",
                "prompt_sha256": preflight_record["prompt_sha256"],
                "prompt_tokens": preflight_record["prompt_tokens"],
                "prompt_tokenizer": preflight_record["prompt_tokenizer"],
                "window_prompt_tokens": WINDOW_PROMPT_TOKENS,
                "tokenize_prompt_limit": TOKENIZE_PROMPT_LIMIT,
                "server_prompt_token_overhead": SERVER_PROMPT_TOKEN_OVERHEAD,
                "predicted_server_prompt_tokens": preflight_record["predicted_server_prompt_tokens"],
                "server_prompt_tokens": server_prompt_tokens,
                "window_start_char": start,
                "window_start_location": preflight_record["window_start_location"],
                "window_history_chars": len(suffix),
                "window_history_sha256": sha256_text(suffix),
                "window_history_tokens": preflight_record["window_history_tokens"],
                "window_history_tokenizer": preflight_record["window_history_tokenizer"],
                "answer_max_tokens_requested": ANSWER_MAX_TOKENS,
                "context_safety_margin": CONTEXT_SAFETY_MARGIN,
                "thinking_enabled": True,
                "thinking_budget_tokens": 10_000,
                "thinking_budget_enforced_by": "llama-server:--reasoning-budget",
                "answer": answer,
                "answer_sha256": sha256_text(answer),
                "answer_finish_reason": result.get("finish_reason"),
                "answer_usage": usage,
                "answer_timing": result.get("timing"),
                "answer_retry_timing": result.get("retry_timing"),
                "reasoning": result.get("reasoning") if args.save_reasoning else None,
                "completed_at": compact.now_iso(),
            }
            checkpoint = {
                "method": METHOD_NAME,
                "method_config_sha256": method_config_sha256(args),
                "stable_sample_id": sid,
                **base_row(context),
                **provenance(context),
                "history_sha256": sha256_text(history),
                "history_chars": len(history),
                "final": final,
            }
            write_json_atomic(path, checkpoint)
            materialize_rows(root, context, checkpoint, args)
            completed += 1
            evaluation = compact.evaluate_response(context["sample"], answer)
            print(f"[answer] sid={sid} score={evaluation['score']}", flush=True)
        except Exception as exc:
            failure = {
                **base_row(context),
                "method": METHOD_NAME,
                "status": "failed",
                "error": str(exc),
                "time": compact.now_iso(),
            }
            compact.append_jsonl(paths["terminal"], failure)
            failures.append(failure)
            print(f"[failure] sid={sid} {exc}", flush=True)
            if not args.continue_on_error:
                raise
    if failures:
        write_json_atomic(paths["batch_failures"], failures)
    return {
        "method": METHOD_NAME,
        "requested_count": len(selected),
        "completed_count": completed,
        "failure_count": len(failures),
    }


def index_rows(
    rows: list[dict[str, Any]], label: str, expected: set[str], failures: list[str]
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("stable_sample_id") or "")
        if not sid:
            failures.append(f"{label}: missing stable_sample_id")
        elif sid in indexed:
            failures.append(f"{label}: duplicate stable_sample_id={sid}")
        else:
            indexed[sid] = row
    unexpected = sorted(set(indexed) - expected)
    if unexpected:
        failures.append(f"{label}: unexpected IDs {','.join(unexpected[:3])}")
    return indexed


def validate(root: Path, args: argparse.Namespace, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    paths = output_paths(root)
    expected = {str(context["manifest"]["stable_sample_id"]) for context in inputs}
    failures: list[str] = []
    if not paths["run_config"].is_file():
        failures.append("missing run config")
    else:
        config = json.loads(paths["run_config"].read_text(encoding="utf-8"))
        if config.get("method_config_sha256") != method_config_sha256(args):
            failures.append("run config method hash mismatch")
        if config.get("expected_ids") != [context["manifest"]["stable_sample_id"] for context in inputs]:
            failures.append("run config fixed IDs mismatch")
    preflights = index_rows(read_jsonl_optional(paths["preflight"]), "preflight", expected, failures)
    answers = index_rows(read_jsonl_optional(paths["answers"]), "answers", expected, failures)
    evaluations = index_rows(read_jsonl_optional(paths["eval"]), "evaluations", expected, failures)
    manifests = index_rows(read_jsonl_optional(paths["manifest"]), "manifests", expected, failures)
    checkpoint_files = list(paths["checkpoints"].glob("*.json")) if paths["checkpoints"].is_dir() else []
    checkpoint_ids = {path.stem for path in checkpoint_files}
    extra_checkpoints = sorted(checkpoint_ids - expected)
    if extra_checkpoints:
        failures.append(f"checkpoints: unexpected IDs {','.join(extra_checkpoints[:3])}")

    usages: list[dict[str, Any]] = []
    correct = 0
    completed_ids: set[str] = set()
    for context in inputs:
        sid = str(context["manifest"]["stable_sample_id"])
        path = checkpoint_path(root, sid)
        if not path.is_file():
            failures.append(f"{sid}: missing checkpoint")
            continue
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        if not checkpoint_is_reusable(checkpoint, context, args):
            failures.append(f"{sid}: invalid checkpoint")
            continue
        completed_ids.add(sid)
        final = checkpoint["final"]
        preflight_record = preflights.get(sid)
        if preflight_record is None or not preflight_is_reusable(preflight_record, context, args):
            failures.append(f"{sid}: missing or invalid preflight")
        elif preflight_record.get("prompt_sha256") != final.get("prompt_sha256"):
            failures.append(f"{sid}: preflight/final prompt mismatch")
        evaluation = compact.evaluate_response(context["sample"], str(final["answer"]))
        correct += int(bool(evaluation["correct"]))
        answer_row = answers.get(sid)
        evaluation_row = evaluations.get(sid)
        manifest_row = manifests.get(sid)
        if answer_row is None or evaluation_row is None or manifest_row is None:
            failures.append(f"{sid}: missing answer/eval/manifest row")
        else:
            if (
                answer_row.get("method") != METHOD_NAME
                or answer_row.get("answer") != final["answer"]
                or answer_row.get("answer_sha256") != final["answer_sha256"]
            ):
                failures.append(f"{sid}: answer row mismatch")
            if (
                evaluation_row.get("score") != evaluation["score"]
                or evaluation_row.get("answer_sha256") != final["answer_sha256"]
            ):
                failures.append(f"{sid}: evaluation row mismatch")
            if (
                manifest_row.get("method") != METHOD_NAME
                or manifest_row.get("method_config_sha256") != method_config_sha256(args)
                or manifest_row.get("checkpoint_sha256") != sha256_text(canonical_json(checkpoint))
                or manifest_row.get("answer_sha256") != final["answer_sha256"]
                or manifest_row.get("eval_score") != evaluation["score"]
            ):
                failures.append(f"{sid}: manifest row mismatch")
        usage = final.get("answer_usage")
        if isinstance(usage, dict):
            usages.append(usage)
    terminals = [
        row
        for row in read_jsonl_optional(paths["terminal"])
        if str(row.get("stable_sample_id")) in expected
    ]
    unresolved = [row for row in terminals if str(row.get("stable_sample_id")) not in completed_ids]
    if unresolved:
        failures.append(f"unresolved terminal failures: {len(unresolved)}")
    report = {
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(args),
        "expected_count": len(expected),
        "checkpoint_count": len(expected & checkpoint_ids),
        "preflight_count": len(expected & set(preflights)),
        "answer_count": len(expected & set(answers)),
        "evaluation_count": len(expected & set(evaluations)),
        "manifest_count": len(expected & set(manifests)),
        "correct_count": correct,
        "observed_accuracy": correct / len(expected),
        "exact_accuracy": correct / len(expected) if not failures else None,
        "api_usage": compact.usage_totals(usages),
        "terminal_failure_history": terminals,
        "unresolved_terminal_failures": unresolved,
        "failures": failures,
        "passed": not failures,
        "validated_at": compact.now_iso(),
    }
    write_json_atomic(paths["validation"], report)
    return report


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    ordered = sorted(values)
    p90_index = max(0, (len(ordered) * 9 + 9) // 10 - 1)
    return {
        "n": len(ordered),
        "mean": round(statistics.mean(ordered), 4),
        "median": round(statistics.median(ordered), 4),
        "p90": round(ordered[p90_index], 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def summarize(root: Path, args: argparse.Namespace, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    paths = output_paths(root)
    expected = {str(context["manifest"]["stable_sample_id"]): context for context in inputs}
    answers = {str(row.get("stable_sample_id")): row for row in read_jsonl_optional(paths["answers"])}
    evaluations = {str(row.get("stable_sample_id")): row for row in read_jsonl_optional(paths["eval"])}
    prompt_tokens: list[float] = []
    history_tokens: list[float] = []
    answer_total_sec: list[float] = []
    answer_ttft_sec: list[float] = []
    server_prompt_tokens: list[float] = []
    scores: list[float] = []
    by_task_type: dict[str, list[float]] = defaultdict(list)
    usages: list[dict[str, Any]] = []
    for sid, context in expected.items():
        evaluation = evaluations.get(sid)
        score = float(evaluation.get("score") or 0.0) if evaluation else 0.0
        scores.append(score)
        by_task_type[str(context["sample"].get("question_type") or "")].append(score)
        answer = answers.get(sid) or {}
        if isinstance(answer.get("prompt_tokens"), (int, float)):
            prompt_tokens.append(float(answer["prompt_tokens"]))
        if isinstance(answer.get("window_history_tokens"), (int, float)):
            history_tokens.append(float(answer["window_history_tokens"]))
        if isinstance(answer.get("server_prompt_tokens"), (int, float)):
            server_prompt_tokens.append(float(answer["server_prompt_tokens"]))
        timing = answer.get("answer_timing") or {}
        if isinstance(timing.get("ttft_sec"), (int, float)):
            answer_ttft_sec.append(float(timing["ttft_sec"]))
        if isinstance(timing.get("total_sec"), (int, float)):
            answer_total_sec.append(float(timing["total_sec"]))
        usage = answer.get("answer_usage")
        if isinstance(usage, dict):
            usages.append(usage)
    report = {
        "method": METHOD_NAME,
        "expected_count": len(expected),
        "answer_count": len(set(answers) & set(expected)),
        "exact_accuracy": sum(score == 1.0 for score in scores) / len(expected),
        "correct_count": sum(score == 1.0 for score in scores),
        "api_usage": compact.usage_totals(usages),
        "window": {
            "budget_scope": "complete_final_prompt",
            "limit_tokens": WINDOW_PROMPT_TOKENS,
            "tokenize_payload_limit": TOKENIZE_PROMPT_LIMIT,
            "server_prompt_template_tokens": SERVER_PROMPT_TOKEN_OVERHEAD,
            "prompt_tokens": distribution(prompt_tokens),
            "server_reported_prompt_tokens": distribution(server_prompt_tokens),
            "history_suffix_tokens": distribution(history_tokens),
        },
        "timing_seconds": {
            "answer_ttft": distribution(answer_ttft_sec),
            "answer_request_total": distribution(answer_total_sec),
        },
        "by_task_type": {
            question_type: {
                "count": len(values),
                "correct_count": sum(score == 1.0 for score in values),
                "exact_accuracy": sum(score == 1.0 for score in values) / len(values),
            }
            for question_type, values in sorted(by_task_type.items())
        },
        "generated_at": compact.now_iso(),
    }
    write_json_atomic(paths["batch_report"], report)
    return report


def self_test() -> None:
    sample = {
        "setting": "ki-c",
        "question_type": "Find Duplicates(Tool)",
        "question": "Does the target appear in both lists?",
    }
    prompt = final_prompt(sample, "[user]\nhello")
    assert "Checkpoint summary" not in prompt
    assert "Retrieved raw history blocks" not in prompt
    assert "earlier history is unavailable" in prompt
    assert message_starts([5, 10], 10) == [0, 7, 10]
    assert WINDOW_PROMPT_TOKENS + ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN < CONTEXT_WINDOW
    assert TOKENIZE_PROMPT_LIMIT + SERVER_PROMPT_TOKEN_OVERHEAD == WINDOW_PROMPT_TOKENS

    class CharacterTokenizer:
        def tokenize(self, text: str) -> tuple[int, str]:
            return len(text), "self-test-character-tokenizer"

    window_sample = {
        "setting": "ki-c",
        "question_type": "Find Duplicates(Tool)",
        "question": "Does the target appear in both lists?",
        "messages": [
            {"role": "user", "content": "a" * 18_000},
            {"role": "assistant", "content": "b" * 18_000},
        ],
    }
    window_history, _ = compact.render_history(window_sample)
    start, tokens, timing = select_history_suffix(
        {"sample": window_sample, "history": window_history}, CharacterTokenizer()
    )
    assert start > 0
    assert tokens <= TOKENIZE_PROMPT_LIMIT
    assert CharacterTokenizer().tokenize(
        final_prompt(window_sample, window_history[start:])
    )[0] <= TOKENIZE_PROMPT_LIMIT
    assert CharacterTokenizer().tokenize(
        final_prompt(window_sample, window_history[start - 1 :])
    )[0] > TOKENIZE_PROMPT_LIMIT
    assert timing["message_boundary_probe_count"] > 0
    assert timing["char_binary_probe_count"] > 0
    print("deepseek-qwen-sliding-window self-test: PASS")


def default_path(relative: str) -> str:
    return str(downstream.REPO_ROOT / relative)


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", default=default_path("DeepseekMillion/manifest.jsonl"))
    parser.add_argument(
        "--summary-tail",
        default=default_path(
            "results/deepseek_million_one_round_summary_tail_1m/contexts/summary_plus_tail.jsonl"
        ),
    )
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--max-call-sec", type=int, default=7200)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--save-reasoning", action="store_true")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    for command in ("verify-inputs", "smoke", "preflight", "run", "validate", "report"):
        add_common(subparsers.add_parser(command))
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    inputs = downstream.select_inputs(args)
    if args.command == "verify-inputs":
        print(json.dumps(downstream.input_verification_report(inputs), ensure_ascii=False, indent=2))
        return
    root = Path(args.output_root).resolve()
    if args.command in {"smoke", "preflight", "run"}:
        write_run_config(root, args, inputs)
    if args.command == "smoke":
        smoke_inputs = [inputs[0]]
        preflight_report = preflight(root, args, inputs, smoke_inputs)
        answer_report = run_answers(root, args, inputs, smoke_inputs)
        print(json.dumps({"preflight": preflight_report, "answer": answer_report}, ensure_ascii=False, indent=2))
    elif args.command == "preflight":
        print(json.dumps(preflight(root, args, inputs), ensure_ascii=False, indent=2))
    elif args.command == "run":
        print(json.dumps(run_answers(root, args, inputs), ensure_ascii=False, indent=2))
    elif args.command == "validate":
        report = validate(root, args, inputs)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    elif args.command == "report":
        print(json.dumps(summarize(root, args, inputs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
