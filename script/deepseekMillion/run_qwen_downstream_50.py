#!/usr/bin/env python3
"""Qwen answer-only CompactOnly and prefix-RAG evaluation for DeepSeek 1M summaries.

The DeepSeek API has already created one fixed summary plus remaining-history
context for the first 50 DeepseekMillion samples.  This runner deliberately
does not compact the source history again.  It reconstructs those samples from
the official extracted archive, verifies the DeepSeek artifact provenance, and
uses Qwen only for final answer generation.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any


HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
COMPACT_ONLY_DIR = REPO_ROOT / "script" / "compactOnly"
COMPACT_RAG_DIR = REPO_ROOT / "script" / "compactRag"
for directory in (COMPACT_ONLY_DIR, COMPACT_RAG_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_two_round_compact_only as compact  # noqa: E402
import run_three_round_compact_rag as rag  # noqa: E402


METHOD_COMPACT_ONLY = "deepseek_1m_summary_tail_qwen_compact_only"
METHOD_COMPACT_RAG = "deepseek_1m_summary_tail_qwen_prefix_rag_jina_t30"
METHOD_OUTPUT_NAMES = {
    METHOD_COMPACT_ONLY: "deepseek_million_qwen_q8_compact_only_50",
    METHOD_COMPACT_RAG: "deepseek_million_qwen_q8_compact_rag_jina_t30_b1024_o128_50",
}
CONTEXT_WINDOW = 262_144
ANSWER_MAX_TOKENS = 20_000
CONTEXT_SAFETY_MARGIN = 1_024
DEFAULT_LIMIT = 50
RAG_TOP_K = 30
RAG_BLOCK_SIZE = 1_024
RAG_CHUNK_OVERLAP = 128
DEFAULT_API_BASE = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "qwen3.6-27b-fp8"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_EMBEDDING_DEVICE = "cuda"
DEFAULT_EMBEDDING_BATCH_SIZE = 32
SUMMARY_TAIL_CONTEXT_FORMAT = "summary_plus_remaining_history_v1"


class ExperimentError(RuntimeError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ExperimentError(f"Missing JSONL file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ExperimentError(f"Malformed JSONL at {path}:{number}: {exc}") from exc
    return rows


def decode_source_jsonl(path: Path) -> list[dict[str, Any]]:
    payload = path.read_bytes().strip()
    if payload and not (payload.startswith(b"{") or payload.startswith(b"[")):
        try:
            payload = base64.b64decode(payload, validate=True)
        except Exception:
            pass
    try:
        return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentError(f"Unable to decode official source JSONL: {path}: {exc}") from exc


def sha256_text(text: str) -> str:
    return compact.sha256_text(text)


def write_json_atomic(path: Path, value: Any) -> None:
    compact.write_json_atomic(path, value)


def append_once(path: Path, row: dict[str, Any]) -> None:
    compact.append_once(path, row, ("stable_sample_id",))


def method_config(method: str, args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {
        "method": method,
        "source_context": "validated_deepseek_summary_plus_remaining_history_v1",
        "source_sample_count": DEFAULT_LIMIT,
        "context_window": CONTEXT_WINDOW,
        "answer_max_tokens": ANSWER_MAX_TOKENS,
        "context_safety_margin": CONTEXT_SAFETY_MARGIN,
        "answer_thinking_enabled": not args.disable_thinking,
        "answer_thinking_budget_enforced_by": "llama-server:--reasoning-budget",
        "answer_thinking_budget_tokens": 10_000 if not args.disable_thinking else 0,
        "api_base": args.api_base,
        "model": args.model,
        "prompt_tokenizer": "llama.cpp:/tokenize",
        "summary_tail_context_format": SUMMARY_TAIL_CONTEXT_FORMAT,
        "rag_corpus_scope": "deepseek_compacted_history_prefix" if method == METHOD_COMPACT_RAG else None,
    }
    if method == METHOD_COMPACT_RAG:
        config.update(
            {
                "rag_top_k": RAG_TOP_K,
                "rag_block_size": RAG_BLOCK_SIZE,
                "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
                "rag_nominal_token_budget": RAG_TOP_K * RAG_BLOCK_SIZE,
                "retrieval_selection_order": "score_desc_chunk_index_tiebreak",
                "retrieval_prompt_order": "chunk_index_ascending_after_top_k",
                "embedding_model_path": str(Path(args.embedding_model_path).resolve()),
                "embedding_device": args.embedding_device,
                "embedding_batch_size": args.embedding_batch_size,
                "rag_chunk_tokenizer_path": str(Path(args.rag_chunk_tokenizer_path).resolve()),
            }
        )
    return config


def method_config_sha256(method: str, args: argparse.Namespace) -> str:
    return sha256_text(canonical_json(method_config(method, args)))


def output_paths(root: Path, method: str) -> dict[str, Path]:
    stem = "compact_only" if method == METHOD_COMPACT_ONLY else "compact_rag"
    return {
        "checkpoints": root / "checkpoints",
        "answers": root / "answers" / f"{stem}.answers.jsonl",
        "eval": root / "eval" / f"{stem}.eval.jsonl",
        "manifest": root / "manifests" / f"{stem}.manifest.jsonl",
        "preflight": root / "preflight" / f"{stem}.jsonl",
        "retrieval": root / "retrieval",
        "rag_smoke": root / "summary" / "rag_smoke.json",
        "run_config": root / "summary" / "run_config.json",
        "validation": root / "summary" / "validation_report.json",
        "batch_report": root / "summary" / "batch_report.json",
        "terminal": root / "status" / "terminal.jsonl",
        "batch_failures": root / "status" / "batch_failures.json",
    }


def method_output_root(output_root: Path, method: str) -> Path:
    """Accept either the shared work root or this method's isolated root."""
    root = output_root.resolve()
    expected_name = METHOD_OUTPUT_NAMES[method]
    return root if root.name == expected_name else root / expected_name


def default_path(relative: str) -> str:
    return str(REPO_ROOT / relative)


def source_sample_path(official_root: Path, source_path: str) -> Path:
    path = (official_root / source_path).resolve()
    try:
        path.relative_to(official_root.resolve())
    except ValueError as exc:
        raise ExperimentError(f"Source path escapes official root: {source_path}") from exc
    return path


def add_metadata(raw: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    sample = dict(raw)
    for key in (
        "stable_sample_id",
        "dataset_index",
        "source_dataset_index",
        "setting",
        "length_bucket",
        "task_type",
        "question_type",
        "source_path",
        "source_line_index",
        "official_id",
        "official_sample_id",
    ):
        if key in manifest:
            sample[key] = manifest[key]
    sample["id"] = raw.get("id", manifest.get("official_id"))
    sample["sample_id"] = raw.get("sample_id", manifest.get("official_sample_id"))
    return sample


def select_inputs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.limit != DEFAULT_LIMIT:
        raise ExperimentError(f"This runner is fixed to the validated first {DEFAULT_LIMIT} DeepseekMillion rows")
    manifests = read_jsonl(Path(args.manifest))[:DEFAULT_LIMIT]
    artifacts = read_jsonl(Path(args.summary_tail))
    if len(manifests) != DEFAULT_LIMIT or len(artifacts) != DEFAULT_LIMIT:
        raise ExperimentError("Expected exactly 50 manifest rows and 50 DeepSeek summary-plus-tail rows")
    artifact_by_id = {str(row.get("stable_sample_id")): row for row in artifacts}
    if len(artifact_by_id) != DEFAULT_LIMIT:
        raise ExperimentError("DeepSeek summary-plus-tail IDs are not unique")
    source_cache: dict[Path, list[dict[str, Any]]] = {}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    official_root = Path(args.official_root).resolve()
    for position, manifest in enumerate(manifests, 1):
        sid = str(manifest.get("stable_sample_id") or "")
        if not sid or sid in seen:
            raise ExperimentError(f"Manifest ID invalid/duplicate at position {position}: {sid}")
        seen.add(sid)
        artifact = artifact_by_id.get(sid)
        if artifact is None:
            raise ExperimentError(f"Missing DeepSeek artifact for {sid}")
        if artifact.get("context_format") != SUMMARY_TAIL_CONTEXT_FORMAT:
            raise ExperimentError(f"Unexpected context format for {sid}: {artifact.get('context_format')}")
        source_path = source_sample_path(official_root, str(manifest.get("source_path") or ""))
        if source_path not in source_cache:
            source_cache[source_path] = decode_source_jsonl(source_path)
        line_index = int(manifest.get("source_line_index", -1))
        rows = source_cache[source_path]
        if not 0 <= line_index < len(rows):
            raise ExperimentError(f"Source line index out of range for {sid}: {source_path}:{line_index}")
        sample = add_metadata(rows[line_index], manifest)
        history, _ = compact.render_history(sample)
        cursor = int(artifact.get("compacted_cursor", -1))
        if not 0 <= cursor <= len(history):
            raise ExperimentError(f"Compacted cursor out of range for {sid}: {cursor}")
        summary = str(artifact.get("summary") or "")
        tail = history[cursor:]
        combined_context = compact.build_summary_tail_context(summary, tail)
        checks = {
            "stable_sample_id": sid
            == sha256_text(
                "|".join(
                    [
                        "AgentLongBench",
                        str(manifest.get("source_path") or ""),
                        str(rows[line_index].get("id", rows[line_index].get("sample_id"))),
                        str(line_index),
                    ]
                )
            ),
            "official_sample_sha256": sha256_text(canonical_json(rows[line_index]))
            == manifest.get("official_sample_sha256"),
            "official_id": rows[line_index].get("id") == manifest.get("official_id"),
            "official_sample_id": rows[line_index].get("sample_id")
            == manifest.get("official_sample_id"),
            "dataset_index": int(manifest.get("dataset_index", -1)) == int(artifact.get("dataset_index", -2)),
            "history_sha256": sha256_text(history) == artifact.get("history_sha256"),
            "history_chars": len(history) == int(artifact.get("history_chars", -1)),
            "tail": tail == str(artifact.get("tail") or ""),
            "tail_sha256": sha256_text(tail) == artifact.get("tail_sha256"),
            "tail_chars": len(tail) == int(artifact.get("tail_chars", -1)),
            "summary_sha256": sha256_text(summary) == artifact.get("summary_sha256"),
            "combined_context": combined_context == artifact.get("combined_context"),
            "combined_context_sha256": sha256_text(combined_context) == artifact.get("combined_context_sha256"),
            "combined_context_chars": len(combined_context) == int(artifact.get("combined_context_chars", -1)),
            "tail_present": bool(tail) == bool(artifact.get("tail_present")),
        }
        failed = [key for key, passed in checks.items() if not passed]
        if failed:
            raise ExperimentError(f"DeepSeek artifact provenance mismatch for {sid}: {', '.join(failed)}")
        selected.append(
            {
                "position": position,
                "manifest": manifest,
                "artifact": artifact,
                "sample": sample,
                "history": history,
                "prefix": history[:cursor],
                "tail": tail,
                "summary": summary,
                "combined_context": combined_context,
            }
        )
    return selected


def answer_prompt(method: str, context: dict[str, Any], retrieval: dict[str, Any] | None = None) -> str:
    if method == METHOD_COMPACT_ONLY:
        return compact.final_answer_prompt(context["sample"], context["summary"], context["tail"])
    if retrieval is None:
        raise ExperimentError("Compact+RAG prompt requires a retrieval checkpoint")
    return rag.final_answer_prompt(
        context["sample"],
        context["summary"],
        context["tail"],
        list(retrieval.get("retrieved_blocks") or []),
    )


def input_verification_report(inputs: list[dict[str, Any]]) -> dict[str, Any]:
    tail_count = sum(bool(context["tail"]) for context in inputs)
    return {
        "expected_count": len(inputs),
        "stable_sample_ids": [context["manifest"]["stable_sample_id"] for context in inputs],
        "tail_present_count": tail_count,
        "empty_tail_count": len(inputs) - tail_count,
        "history_chars_min": min(len(context["history"]) for context in inputs),
        "history_chars_max": max(len(context["history"]) for context in inputs),
        "verified_at": compact.now_iso(),
    }


def checkpoint_path(root: Path, sid: str) -> Path:
    return output_paths(root, METHOD_COMPACT_ONLY)["checkpoints"] / f"{sid}.json"


def base_row(context: dict[str, Any], total: int) -> dict[str, Any]:
    sample = context["sample"]
    manifest = context["manifest"]
    return {
        "stable_sample_id": str(manifest["stable_sample_id"]),
        "dataset_index": int(manifest["dataset_index"]),
        "total": total,
        "official_id": manifest.get("official_id"),
        "sample_id": manifest.get("official_sample_id"),
        "setting": sample.get("setting"),
        "question_type": sample.get("question_type"),
        "task_type": sample.get("task_type"),
        "source_path": manifest.get("source_path"),
        "source_line_index": manifest.get("source_line_index"),
        "length_bucket": manifest.get("length_bucket"),
    }


def provenance(context: dict[str, Any]) -> dict[str, Any]:
    artifact = context["artifact"]
    return {
        "source_summary_tail_method": artifact.get("method"),
        "source_summary_tail_method_config_sha256": artifact.get("method_config_sha256"),
        "source_summary_tail_context_format": artifact.get("context_format"),
        "history_sha256": artifact.get("history_sha256"),
        "history_chars": artifact.get("history_chars"),
        "compacted_cursor": artifact.get("compacted_cursor"),
        "compacted_cursor_location": artifact.get("compacted_cursor_location"),
        "prefix_sha256": sha256_text(context["prefix"]),
        "prefix_chars": len(context["prefix"]),
        "summary_sha256": artifact.get("summary_sha256"),
        "tail_sha256": artifact.get("tail_sha256"),
        "tail_chars": artifact.get("tail_chars"),
        "combined_context_sha256": artifact.get("combined_context_sha256"),
        "combined_context_chars": artifact.get("combined_context_chars"),
    }


def read_checkpoint(root: Path, sid: str) -> dict[str, Any] | None:
    path = checkpoint_path(root, sid)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_run_config(root: Path, method: str, args: argparse.Namespace, inputs: list[dict[str, Any]]) -> None:
    payload = {
        **method_config(method, args),
        "method_config_sha256": method_config_sha256(method, args),
        "manifest_path": str(Path(args.manifest).resolve()),
        "summary_tail_path": str(Path(args.summary_tail).resolve()),
        "official_root": str(Path(args.official_root).resolve()),
        "expected_ids": [row["manifest"]["stable_sample_id"] for row in inputs],
        "generated_at": compact.now_iso(),
    }
    path = output_paths(root, method)["run_config"]
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("method_config_sha256") != payload["method_config_sha256"]:
            raise ExperimentError(f"Output root has a different method config: {root}")
        if existing.get("expected_ids") != payload["expected_ids"]:
            raise ExperimentError(f"Output root has a different fixed sample set: {root}")
        return
    write_json_atomic(path, payload)


def make_client(args: argparse.Namespace) -> compact.ApiClient:
    return compact.ApiClient(args.api_base, args.model, args.api_key, args.timeout_sec, args.max_call_sec)


def preflight_method(
    method: str,
    root: Path,
    args: argparse.Namespace,
    inputs: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    client = make_client(args)
    paths = output_paths(root, method)
    existing = {str(row.get("stable_sample_id")): row for row in read_jsonl_optional(paths["preflight"])}
    records: list[dict[str, Any]] = []
    selected = candidates or inputs
    for context in selected:
        sid = str(context["manifest"]["stable_sample_id"])
        retrieval = load_retrieval(paths["retrieval"], sid) if method == METHOD_COMPACT_RAG else None
        prompt = answer_prompt(method, context, retrieval)
        prompt_sha256 = sha256_text(prompt)
        old = existing.get(sid)
        if old and old.get("prompt_sha256") == prompt_sha256:
            records.append(old)
            continue
        tokens, tokenizer, timing = client.tokenize_timed(prompt)
        fits = tokens + ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN <= CONTEXT_WINDOW
        row = {
            **base_row(context, len(inputs)),
            "method": method,
            "method_config_sha256": method_config_sha256(method, args),
            "prompt_sha256": prompt_sha256,
            "prompt_tokens": tokens,
            "prompt_tokenizer": tokenizer,
            "tokenize_timing": timing,
            "answer_max_tokens": ANSWER_MAX_TOKENS,
            "context_safety_margin": CONTEXT_SAFETY_MARGIN,
            "context_window": CONTEXT_WINDOW,
            "fits": fits,
            **provenance(context),
        }
        append_once(paths["preflight"], row)
        records.append(row)
    failures = [row["stable_sample_id"] for row in records if not row.get("fits")]
    report = {
        "method": method,
        "expected_count": len(inputs),
        "requested_count": len(selected),
        "preflight_count": len(records),
        "max_prompt_tokens": max(int(row["prompt_tokens"]) for row in records),
        "failures": failures,
        "passed": not failures and len(records) == len(inputs),
        "generated_at": compact.now_iso(),
    }
    write_json_atomic(root / "summary" / "preflight_report.json", report)
    if failures:
        raise ExperimentError(f"Preflight context overflow for {len(failures)} samples")
    return report


def read_jsonl_optional(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return read_jsonl(path)


def retrieval_path(root: Path, sid: str) -> Path:
    return root / f"{sid}.json"


def load_retrieval(root: Path, sid: str) -> dict[str, Any]:
    path = retrieval_path(root, sid)
    if not path.is_file():
        raise ExperimentError(f"Missing prefix RAG checkpoint for {sid}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_retrieval(context: dict[str, Any], retrieval: dict[str, Any], args: argparse.Namespace) -> list[str]:
    failures: list[str] = []
    blocks = list(retrieval.get("retrieved_blocks") or [])
    if retrieval.get("corpus_scope") != "deepseek_compacted_history_prefix":
        failures.append("corpus_scope")
    if retrieval.get("history_sha256") != sha256_text(context["history"]):
        failures.append("history_sha256")
    if retrieval.get("prefix_sha256") != sha256_text(context["prefix"]):
        failures.append("prefix_sha256")
    if retrieval.get("compacted_cursor") != context["artifact"].get("compacted_cursor"):
        failures.append("compacted_cursor")
    if retrieval.get("top_k") != RAG_TOP_K or len(blocks) != RAG_TOP_K:
        failures.append("strict_top_k")
    if retrieval.get("block_size") != RAG_BLOCK_SIZE or retrieval.get("chunk_overlap") != RAG_CHUNK_OVERLAP:
        failures.append("chunk_config")
    if any(int(block.get("chunk_tokens") or 0) > RAG_BLOCK_SIZE for block in blocks):
        failures.append("chunk_tokens")
    indices = [int(block.get("chunk_index", -1)) for block in blocks]
    if indices != sorted(indices) or len(set(indices)) != len(indices):
        failures.append("prompt_order")
    ranks = {int(block.get("rank", -1)) for block in blocks}
    if ranks != set(range(1, RAG_TOP_K + 1)):
        failures.append("relevance_ranks")
    if any(bool(block.get("embedding_truncated")) for block in blocks):
        failures.append("embedding_truncation")
    if retrieval.get("embedding_device") != args.embedding_device:
        failures.append("embedding_device")
    return failures


def prepare_rag(root: Path, args: argparse.Namespace, inputs: list[dict[str, Any]], smoke_only: bool) -> dict[str, Any]:
    rag.configure_rag_parameters(RAG_TOP_K, RAG_BLOCK_SIZE, RAG_CHUNK_OVERLAP)
    retriever = rag.RagRetriever(
        args.embedding_model_path,
        args.rag_chunk_tokenizer_path,
        args.embedding_device,
        args.embedding_batch_size,
    )
    candidates = inputs
    if smoke_only:
        candidates = [inputs[0]]
    completed: list[str] = []
    for context in candidates:
        sid = str(context["manifest"]["stable_sample_id"])
        target = retrieval_path(output_paths(root, METHOD_COMPACT_RAG)["retrieval"], sid)
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if not validate_retrieval(context, existing, args):
                completed.append(sid)
                continue
            raise ExperimentError(f"Existing RAG checkpoint has a different configuration for {sid}: {target}")
        result = retriever.retrieve(context["prefix"], str(context["sample"].get("question") or ""), RAG_TOP_K, RAG_BLOCK_SIZE, RAG_CHUNK_OVERLAP)
        result.update(
            {
                **base_row(context, len(inputs)),
                "method": METHOD_COMPACT_RAG,
                "method_config_sha256": method_config_sha256(METHOD_COMPACT_RAG, args),
                "corpus_scope": "deepseek_compacted_history_prefix",
                "rag_nominal_token_budget": RAG_TOP_K * RAG_BLOCK_SIZE,
                "history_sha256": sha256_text(context["history"]),
                "history_chars": len(context["history"]),
                "prefix_sha256": sha256_text(context["prefix"]),
                "prefix_chars": len(context["prefix"]),
                "compacted_cursor": context["artifact"]["compacted_cursor"],
                "source_summary_tail_sha256": context["artifact"]["combined_context_sha256"],
                "created_at": compact.now_iso(),
            }
        )
        failures = validate_retrieval(context, result, args)
        if failures:
            raise ExperimentError(f"Generated RAG checkpoint invalid for {sid}: {', '.join(failures)}")
        write_json_atomic(target, result)
        completed.append(sid)
        print(f"[rag] sid={sid} blocks={result['total_blocks']} retrieved={len(result['retrieved_blocks'])}", flush=True)
    report = {
        "method": METHOD_COMPACT_RAG,
        "smoke_only": smoke_only,
        "processed_count": len(completed),
        "stable_sample_ids": completed,
        "rag_top_k": RAG_TOP_K,
        "rag_block_size": RAG_BLOCK_SIZE,
        "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
        "rag_nominal_token_budget": RAG_TOP_K * RAG_BLOCK_SIZE,
        "corpus_scope": "deepseek_compacted_history_prefix",
        "retriever_config": retriever.config,
        "generated_at": compact.now_iso(),
    }
    if smoke_only:
        write_json_atomic(output_paths(root, METHOD_COMPACT_RAG)["rag_smoke"], report)
    return report


def preflight_record(paths: dict[str, Path], sid: str, prompt_sha256: str) -> dict[str, Any]:
    records = {str(row.get("stable_sample_id")): row for row in read_jsonl_optional(paths["preflight"])}
    record = records.get(sid)
    if not record or record.get("prompt_sha256") != prompt_sha256 or not record.get("fits"):
        raise ExperimentError(f"Missing matching successful preflight for {sid}")
    return record


def assert_reusable_checkpoint(
    method: str,
    checkpoint: dict[str, Any],
    context: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    sid = str(context["manifest"]["stable_sample_id"])
    if checkpoint.get("method") != method:
        raise ExperimentError(f"Checkpoint method mismatch for {sid}")
    if checkpoint.get("method_config_sha256") != method_config_sha256(method, args):
        raise ExperimentError(f"Checkpoint method config mismatch for {sid}")
    for key, value in provenance(context).items():
        if checkpoint.get(key) != value:
            raise ExperimentError(f"Checkpoint provenance mismatch for {sid}: {key}")
    final = checkpoint.get("final") or {}
    if not final.get("answer") or final.get("answer_finish_reason") == "length":
        raise ExperimentError(f"Checkpoint has no reusable answer for {sid}")


def materialize_final_rows(
    method: str,
    root: Path,
    context: dict[str, Any],
    checkpoint: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Idempotently materialize all denormalized rows from a completed checkpoint."""
    assert_reusable_checkpoint(method, checkpoint, context, args)
    paths = output_paths(root, method)
    final = checkpoint["final"]
    answer = str(final["answer"])
    evaluation = compact.evaluate_response(context["sample"], answer)
    answer_row = {**base_row(context, 50), "method": method, "answer": answer, **final}
    eval_row = {
        **base_row(context, 50),
        "method": method,
        **evaluation,
        "answer_sha256": final["answer_sha256"],
    }
    manifest_row = {
        **base_row(context, 50),
        "method": method,
        "method_config_sha256": method_config_sha256(method, args),
        "checkpoint_sha256": sha256_text(canonical_json(checkpoint)),
        "answer_sha256": final["answer_sha256"],
        "eval_score": evaluation["score"],
        "completed_at": final["completed_at"],
    }
    append_once(paths["answers"], answer_row)
    append_once(paths["eval"], eval_row)
    append_once(paths["manifest"], manifest_row)


def run_answers(
    method: str,
    root: Path,
    args: argparse.Namespace,
    inputs: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    client = make_client(args)
    paths = output_paths(root, method)
    failures: list[dict[str, Any]] = []
    completed = 0
    selected = candidates or inputs
    for context in selected:
        sid = str(context["manifest"]["stable_sample_id"])
        checkpoint = read_checkpoint(root, sid)
        if checkpoint and (checkpoint.get("final") or {}).get("answer"):
            materialize_final_rows(method, root, context, checkpoint, args)
            completed += 1
            print(f"[resume] sid={sid}", flush=True)
            continue
        retrieval = load_retrieval(paths["retrieval"], sid) if method == METHOD_COMPACT_RAG else None
        if retrieval is not None:
            invalid = validate_retrieval(context, retrieval, args)
            if invalid:
                raise ExperimentError(f"Invalid RAG checkpoint for {sid}: {', '.join(invalid)}")
        prompt = answer_prompt(method, context, retrieval)
        prompt_sha256 = sha256_text(prompt)
        preflight = preflight_record(paths, sid, prompt_sha256)
        try:
            result = compact.call_with_retries(
                client,
                prompt,
                ANSWER_MAX_TOKENS,
                not args.disable_thinking,
                args.attempts,
            )
            answer = str(result.get("content") or "")
            if not answer or result.get("finish_reason") == "length":
                raise ExperimentError(f"Invalid answer response for {sid}: finish_reason={result.get('finish_reason')}")
            evaluation = compact.evaluate_response(context["sample"], answer)
            final = {
                "prompt_mode": "deepseek_summary_tail_plus_question"
                if method == METHOD_COMPACT_ONLY
                else "deepseek_summary_tail_plus_prefix_rag_plus_question",
                "prompt_sha256": prompt_sha256,
                "prompt_tokens": preflight["prompt_tokens"],
                "prompt_tokenizer": preflight["prompt_tokenizer"],
                "answer_max_tokens_requested": ANSWER_MAX_TOKENS,
                "thinking_enabled": not args.disable_thinking,
                "thinking_budget_tokens": 10_000 if not args.disable_thinking else 0,
                "thinking_budget_enforced_by": "llama-server:--reasoning-budget" if not args.disable_thinking else None,
                "answer": answer,
                "answer_sha256": sha256_text(answer),
                "answer_finish_reason": result.get("finish_reason"),
                "answer_usage": result.get("usage"),
                "answer_timing": result.get("timing"),
                "answer_retry_timing": result.get("retry_timing"),
                "reasoning": result.get("reasoning") if args.save_reasoning else None,
                "retrieval_sha256": sha256_text(canonical_json(retrieval)) if retrieval is not None else None,
                "completed_at": compact.now_iso(),
            }
            checkpoint = {
                "method": method,
                "method_config_sha256": method_config_sha256(method, args),
                "stable_sample_id": sid,
                **base_row(context, len(inputs)),
                **provenance(context),
                "final": final,
            }
            write_json_atomic(checkpoint_path(root, sid), checkpoint)
            materialize_final_rows(method, root, context, checkpoint, args)
            completed += 1
            print(f"[answer] sid={sid} score={evaluation['score']}", flush=True)
        except Exception as exc:
            failure = {**base_row(context, len(inputs)), "method": method, "status": "failed", "error": str(exc), "time": compact.now_iso()}
            compact.append_jsonl(paths["terminal"], failure)
            failures.append(failure)
            print(f"[failure] sid={sid} {exc}", flush=True)
            if not args.continue_on_error:
                raise
    if failures:
        write_json_atomic(paths["batch_failures"], failures)
    return {
        "method": method,
        "requested_count": len(selected),
        "completed_count": completed,
        "failure_count": len(failures),
    }


def validate_method(method: str, root: Path, args: argparse.Namespace, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    paths = output_paths(root, method)
    expected = {str(context["manifest"]["stable_sample_id"]) for context in inputs}
    failures: list[str] = []

    def index_rows(path: Path, label: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for row in read_jsonl_optional(path):
            sid = str(row.get("stable_sample_id") or "")
            if not sid:
                failures.append(f"{label}: missing stable_sample_id")
                continue
            if sid in indexed:
                failures.append(f"{label}: duplicate row for {sid}")
                continue
            indexed[sid] = row
        extra = sorted(set(indexed) - expected)
        if extra:
            failures.append(f"{label}: unexpected IDs {','.join(extra[:3])}")
        return indexed

    run_config = None
    if not paths["run_config"].is_file():
        failures.append("missing run config")
    else:
        run_config = json.loads(paths["run_config"].read_text(encoding="utf-8"))
        if run_config.get("method_config_sha256") != method_config_sha256(method, args):
            failures.append("run config method hash mismatch")
        if run_config.get("expected_ids") != [row["manifest"]["stable_sample_id"] for row in inputs]:
            failures.append("run config fixed IDs mismatch")

    preflights = index_rows(paths["preflight"], "preflight")
    answers = index_rows(paths["answers"], "answers")
    evaluations = index_rows(paths["eval"], "evaluations")
    manifests = index_rows(paths["manifest"], "manifests")
    checkpoint_files = list(paths["checkpoints"].glob("*.json")) if paths["checkpoints"].is_dir() else []
    checkpoint_ids = {path.stem for path in checkpoint_files}
    extra_checkpoints = sorted(checkpoint_ids - expected)
    if extra_checkpoints:
        failures.append(f"checkpoints: unexpected IDs {','.join(extra_checkpoints[:3])}")
    if method == METHOD_COMPACT_RAG:
        retrieval_files = list(paths["retrieval"].glob("*.json")) if paths["retrieval"].is_dir() else []
        extra_retrievals = sorted({path.stem for path in retrieval_files} - expected)
        if extra_retrievals:
            failures.append(f"retrieval: unexpected IDs {','.join(extra_retrievals[:3])}")

    usages: list[dict[str, Any]] = []
    correct = 0
    for context in inputs:
        sid = str(context["manifest"]["stable_sample_id"])
        checkpoint = read_checkpoint(root, sid)
        if checkpoint is None:
            failures.append(f"{sid}: missing checkpoint")
            continue
        if checkpoint.get("method") != method or checkpoint.get("method_config_sha256") != method_config_sha256(method, args):
            failures.append(f"{sid}: method config mismatch")
        for key, expected_value in provenance(context).items():
            if checkpoint.get(key) != expected_value:
                failures.append(f"{sid}: provenance {key}")
        final = checkpoint.get("final") or {}
        if not final.get("answer") or final.get("answer_finish_reason") == "length":
            failures.append(f"{sid}: invalid final answer")
            continue
        if final.get("answer_sha256") != sha256_text(str(final["answer"])):
            failures.append(f"{sid}: final answer hash")
        if final.get("answer_max_tokens_requested") != ANSWER_MAX_TOKENS:
            failures.append(f"{sid}: answer max tokens")
        if final.get("thinking_budget_tokens") != (0 if args.disable_thinking else 10_000):
            failures.append(f"{sid}: thinking budget")
        evaluation = compact.evaluate_response(context["sample"], str(final["answer"]))
        correct += int(bool(evaluation["correct"]))
        preflight = preflights.get(sid)
        if preflight is None:
            failures.append(f"{sid}: missing preflight row")
        elif (
            not preflight.get("fits")
            or preflight.get("prompt_sha256") != final.get("prompt_sha256")
            or preflight.get("answer_max_tokens") != ANSWER_MAX_TOKENS
        ):
            failures.append(f"{sid}: preflight mismatch")
        answer_row = answers.get(sid)
        evaluation_row = evaluations.get(sid)
        manifest_row = manifests.get(sid)
        if answer_row is None or evaluation_row is None or manifest_row is None:
            failures.append(f"{sid}: missing answer/eval/manifest row")
        else:
            if (
                answer_row.get("method") != method
                or answer_row.get("answer") != final["answer"]
                or answer_row.get("answer_sha256") != final["answer_sha256"]
            ):
                failures.append(f"{sid}: answer row mismatch")
            if evaluations[sid].get("score") != evaluation["score"]:
                failures.append(f"{sid}: evaluation mismatch")
            if evaluation_row.get("answer_sha256") != final["answer_sha256"]:
                failures.append(f"{sid}: evaluation answer hash")
            if (
                manifest_row.get("method") != method
                or manifest_row.get("method_config_sha256") != method_config_sha256(method, args)
                or manifest_row.get("checkpoint_sha256") != sha256_text(canonical_json(checkpoint))
                or manifest_row.get("answer_sha256") != final["answer_sha256"]
                or manifest_row.get("eval_score") != evaluation["score"]
            ):
                failures.append(f"{sid}: manifest row mismatch")
        if method == METHOD_COMPACT_RAG:
            try:
                retrieval = load_retrieval(paths["retrieval"], sid)
                invalid = validate_retrieval(context, retrieval, args)
                if invalid:
                    failures.append(f"{sid}: retrieval {', '.join(invalid)}")
            except ExperimentError as exc:
                failures.append(str(exc))
        usage = final.get("answer_usage")
        if isinstance(usage, dict):
            usages.append(usage)
    terminal = [row for row in read_jsonl_optional(paths["terminal"]) if str(row.get("stable_sample_id")) in expected]
    completed_ids = {
        sid
        for sid in expected
        if (checkpoint := read_checkpoint(root, sid))
        and (checkpoint.get("final") or {}).get("answer")
        and (checkpoint.get("final") or {}).get("answer_finish_reason") != "length"
    }
    unresolved_terminal = [row for row in terminal if str(row.get("stable_sample_id")) not in completed_ids]
    if unresolved_terminal:
        failures.append(f"unresolved terminal failures: {len(unresolved_terminal)}")
    totals = compact.usage_totals(usages)
    report = {
        "method": method,
        "method_config_sha256": method_config_sha256(method, args),
        "expected_count": len(expected),
        "checkpoint_count": len(expected & checkpoint_ids),
        "preflight_count": len(expected & set(preflights)),
        "answer_count": len(expected & set(answers)),
        "evaluation_count": len(expected & set(evaluations)),
        "manifest_count": len(expected & set(manifests)),
        "correct_count": correct,
        "observed_accuracy": correct / len(expected),
        "exact_accuracy": correct / len(expected) if not failures else None,
        "api_usage": totals,
        "terminal_failure_history": terminal,
        "unresolved_terminal_failures": unresolved_terminal,
        "failures": failures,
        "passed": not failures,
        "validated_at": compact.now_iso(),
    }
    write_json_atomic(paths["validation"], report)
    write_json_atomic(paths["batch_report"], report)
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


def summarize_rag(root: Path, args: argparse.Namespace, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    paths = output_paths(root, METHOD_COMPACT_RAG)
    expected_ids = {str(context["manifest"]["stable_sample_id"]) for context in inputs}
    answers = {
        str(row.get("stable_sample_id")): row
        for row in read_jsonl_optional(paths["answers"])
        if str(row.get("stable_sample_id")) in expected_ids
    }
    evaluations = {
        str(row.get("stable_sample_id")): row
        for row in read_jsonl_optional(paths["eval"])
        if str(row.get("stable_sample_id")) in expected_ids
    }
    retrievals = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in paths["retrieval"].glob("*.json")
    }
    prompt_tokens: list[float] = []
    answer_ttft_sec: list[float] = []
    answer_total_sec: list[float] = []
    retrieved_block_counts: list[float] = []
    candidate_block_counts: list[float] = []
    retrieved_chunk_tokens: list[float] = []
    usages: list[dict[str, Any]] = []
    correct = 0
    for sid in expected_ids:
        answer = answers.get(sid) or {}
        evaluation = evaluations.get(sid) or {}
        retrieval = retrievals.get(sid) or {}
        correct += int(bool(evaluation.get("correct")))
        if isinstance(answer.get("prompt_tokens"), (int, float)):
            prompt_tokens.append(float(answer["prompt_tokens"]))
        timing = answer.get("answer_timing") or {}
        if isinstance(timing.get("ttft_sec"), (int, float)):
            answer_ttft_sec.append(float(timing["ttft_sec"]))
        if isinstance(timing.get("total_sec"), (int, float)):
            answer_total_sec.append(float(timing["total_sec"]))
        usage = answer.get("answer_usage")
        if isinstance(usage, dict):
            usages.append(usage)
        blocks = list(retrieval.get("retrieved_blocks") or [])
        retrieved_block_counts.append(float(len(blocks)))
        if isinstance(retrieval.get("total_blocks"), (int, float)):
            candidate_block_counts.append(float(retrieval["total_blocks"]))
        retrieved_chunk_tokens.append(float(sum(int(block.get("chunk_tokens") or 0) for block in blocks)))
    report = {
        "method": METHOD_COMPACT_RAG,
        "method_config_sha256": method_config_sha256(METHOD_COMPACT_RAG, args),
        "expected_count": len(expected_ids),
        "answer_count": len(answers),
        "evaluation_count": len(evaluations),
        "retrieval_count": len(expected_ids & set(retrievals)),
        "correct_count": correct,
        "exact_accuracy": correct / len(expected_ids),
        "api_usage": compact.usage_totals(usages),
        "rag": {
            "top_k": RAG_TOP_K,
            "block_size": RAG_BLOCK_SIZE,
            "chunk_overlap": RAG_CHUNK_OVERLAP,
            "nominal_token_budget": RAG_TOP_K * RAG_BLOCK_SIZE,
            "retrieved_blocks": distribution(retrieved_block_counts),
            "candidate_blocks": distribution(candidate_block_counts),
            "retrieved_chunk_tokens": distribution(retrieved_chunk_tokens),
        },
        "prompt_tokens": distribution(prompt_tokens),
        "timing_seconds": {
            "answer_ttft": distribution(answer_ttft_sec),
            "answer_request_total": distribution(answer_total_sec),
        },
        "generated_at": compact.now_iso(),
    }
    write_json_atomic(paths["batch_report"], report)
    return report


def self_test() -> None:
    history = "earlier-history" + "tail-history"
    summary = "summary"
    artifact = {
        "compacted_cursor": len("earlier-history"),
        "tail": "tail-history",
        "context_format": SUMMARY_TAIL_CONTEXT_FORMAT,
    }
    assert history[: artifact["compacted_cursor"]] == "earlier-history"
    assert history[artifact["compacted_cursor"] :] == artifact["tail"]
    assert compact.build_summary_tail_context(summary, artifact["tail"]).startswith("Checkpoint summary")
    assert RAG_TOP_K * RAG_BLOCK_SIZE == 30_720
    ranks = [{"rank": 1, "chunk_index": 3}, {"rank": 2, "chunk_index": 1}]
    assert [item["chunk_index"] for item in sorted(ranks, key=lambda item: item["chunk_index"])] == [1, 3]
    assert ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN < CONTEXT_WINDOW
    assert method_output_root(Path("/tmp/work"), METHOD_COMPACT_ONLY).name == METHOD_OUTPUT_NAMES[METHOD_COMPACT_ONLY]
    assert method_output_root(Path("/tmp/work"), METHOD_COMPACT_RAG).name == METHOD_OUTPUT_NAMES[METHOD_COMPACT_RAG]
    print("deepseek-qwen-downstream self-test: PASS")


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", default=default_path("DeepseekMillion/manifest.jsonl"))
    parser.add_argument(
        "--summary-tail",
        default=default_path("results/deepseek_million_one_round_summary_tail_1m/contexts/summary_plus_tail.jsonl"),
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
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--save-reasoning", action="store_true")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument(
        "--embedding-model-path",
        default="/root/blockdata/models/jinaai/jina-embeddings-v2-small-en",
    )
    parser.add_argument("--rag-chunk-tokenizer-path", default="/root/blockdata/models/tokenizers/Qwen3.6-27B")
    parser.add_argument("--embedding-device", default=DEFAULT_EMBEDDING_DEVICE)
    parser.add_argument("--embedding-batch-size", type=int, default=DEFAULT_EMBEDDING_BATCH_SIZE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    for command in ("verify-inputs", "smoke-compact-only", "preflight-compact-only", "run-compact-only", "rag-smoke", "prepare-rag", "preflight-compact-rag", "run-compact-rag", "validate-compact-only", "validate-compact-rag", "report-compact-rag", "validate", "report"):
        add_common(subparsers.add_parser(command))
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    inputs = select_inputs(args)
    if args.command == "verify-inputs":
        print(json.dumps(input_verification_report(inputs), ensure_ascii=False, indent=2))
        return
    if args.command in {"validate-compact-only", "validate-compact-rag", "report-compact-rag", "validate", "report"}:
        base_root = Path(args.output_root).resolve()
        if args.command == "validate-compact-only":
            methods = (METHOD_COMPACT_ONLY,)
        elif args.command in {"validate-compact-rag", "report-compact-rag"}:
            methods = (METHOD_COMPACT_RAG,)
        else:
            methods = (METHOD_COMPACT_ONLY, METHOD_COMPACT_RAG)
        reports: list[dict[str, Any]] = []
        for current_method in methods:
            current_root = method_output_root(base_root, current_method)
            report = validate_method(current_method, current_root, args, inputs)
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.command != "report" and not all(report["passed"] for report in reports):
            raise ExperimentError("Validation did not pass; inspect the per-method validation report")
        if args.command == "report-compact-rag":
            report = summarize_rag(method_output_root(base_root, METHOD_COMPACT_RAG), args, inputs)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command in {"smoke-compact-only", "preflight-compact-only", "run-compact-only"}:
        method = METHOD_COMPACT_ONLY
    else:
        method = METHOD_COMPACT_RAG
    root = method_output_root(Path(args.output_root), method)
    write_run_config(root, method, args, inputs)
    if args.command == "smoke-compact-only":
        smoke_inputs = [inputs[0]]
        preflight = preflight_method(method, root, args, inputs, candidates=smoke_inputs)
        answer = run_answers(method, root, args, inputs, candidates=smoke_inputs)
        print(json.dumps({"preflight": preflight, "answer": answer}, ensure_ascii=False, indent=2))
    elif args.command == "preflight-compact-only":
        print(json.dumps(preflight_method(method, root, args, inputs), ensure_ascii=False, indent=2))
    elif args.command == "run-compact-only":
        print(json.dumps(run_answers(method, root, args, inputs), ensure_ascii=False, indent=2))
    elif args.command == "rag-smoke":
        print(json.dumps(prepare_rag(root, args, inputs, smoke_only=True), ensure_ascii=False, indent=2))
    elif args.command == "prepare-rag":
        print(json.dumps(prepare_rag(root, args, inputs, smoke_only=False), ensure_ascii=False, indent=2))
    elif args.command == "preflight-compact-rag":
        print(json.dumps(preflight_method(method, root, args, inputs), ensure_ascii=False, indent=2))
    elif args.command == "run-compact-rag":
        print(json.dumps(run_answers(method, root, args, inputs), ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
