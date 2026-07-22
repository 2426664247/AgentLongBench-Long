#!/usr/bin/env python3
"""Two no-question Codex compactions followed by a compact-only answer."""

from __future__ import annotations

import argparse
import ast
import bisect
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.request


DEFAULT_API_BASE = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "qwen3.6-27b-fp8"
DEFAULT_DATASET_PATH: str | None = None
DEFAULT_OUTPUT_ROOT: str | None = None
DEFAULT_API_KEY_FILE: str | None = None
DEFAULT_TOKENIZER_PATH: str | None = None
DEFAULT_TOKENIZER_LABEL: str | None = None
CONTEXT_WINDOW = 262_144
COMPACTION_INPUT_LIMIT = 232_000
SUMMARY_MAX_TOKENS = 25_000
ANSWER_MAX_TOKENS = 20_000
CONTEXT_SAFETY_MARGIN = 1_024
API_TEMPLATE_TOKEN_OVERHEAD = 0
MATERIALIZE_SUMMARY_TAIL = False
SUMMARY_TAIL_CONTEXT_VERSION = "summary_plus_remaining_history_v1"
CARRY_TOKEN_LIMIT = 70_000
COMPRESSION_ROUNDS = 2
METHOD_NAME = "two_no_question_codex_compact_only_with_tail"
SAMPLE_ORDER = "reverse_dataset_order"
TIMING_SCHEMA_VERSION = 2
COMPACT_PROMPT_VERSION = "openai_codex_checkpoint_compact_prompt_v4"
COMPACT_THINKING_BUDGET: int | None = 10_000
# Answer-time reasoning is configured by the llama-server startup flag.  It is
# deliberately kept out of method_config(): existing compact checkpoints were
# created before an answer was requested, and their compact provenance must
# remain reusable when the answer-stage policy is fixed later.
ANSWER_THINKING_BUDGET: int | None = 10_000
THINKING_BUDGET_ENFORCED_BY: str | None = "llama-server:--reasoning-budget"
INPUT_MISS_PRICE_PER_MILLION_USD: float | None = None
INPUT_HIT_PRICE_PER_MILLION_USD: float | None = None
OUTPUT_PRICE_PER_MILLION_USD: float | None = None
METHOD_CONFIG_EXTRA: dict[str, Any] = {}

COUNT_FREQUENCY_TOOL = "Count Frequency(Tool)"
FIND_DUPLICATES_TOOL = "Find Duplicates(Tool)"
FIND_TARGET_OFFSETS_TOOL = "Find Target Offsets(Tool)"
COUNT_CORRECTNESS_ENV = "Count Correctness(Env)"
COUNT_FREQUENCY_ENV = "Count Frequency(Env)"
FIND_ROUND_LARGEST_VALUE_ENV = "Find Round with Largest Value(Env)"
WEIGHTED_SUMMATION_ENV = "Weighted Summation(Env)"
INTERSECTION = "Intersection"

CODEX_COMPACT_PROMPT = """You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:

- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work."""


class ExperimentError(RuntimeError):
    """A non-recoverable experiment invariant violation."""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def now_iso_ms() -> str:
    """Local wall-clock timestamp with milliseconds for persisted timing events."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def seconds_since(started: float) -> float:
    return time.perf_counter() - started


def numeric_usage(usage: dict[str, Any], key: str) -> int | None:
    value = usage.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def rate_per_sec(count: int | None, elapsed: float | None) -> float | None:
    if count is None or elapsed is None or elapsed <= 0:
        return None
    return count / elapsed


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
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


def append_once(path: Path, row: dict[str, Any], fields: tuple[str, ...]) -> None:
    key = tuple(row.get(field) for field in fields)
    for existing in read_jsonl(path):
        if tuple(existing.get(field) for field in fields) == key:
            return
    append_jsonl(path, row)


def sample_id(sample: dict[str, Any]) -> str:
    sid = sample.get("stable_sample_id")
    if sid:
        return str(sid)
    return sha256_text("|".join(str(sample.get(key, "")) for key in ("id", "sample_id", "question_type")))


def load_samples(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ExperimentError(f"No samples found in {path}")
    ids = [sample_id(row) for row in rows]
    if len(ids) != len(set(ids)):
        raise ExperimentError("Dataset stable_sample_id values are not unique")
    return rows


def question_type(sample: dict[str, Any]) -> str:
    return str(sample.get("question_type") or sample.get("task_type") or "")


def knowledge_history_labels(sample: dict[str, Any]) -> tuple[str, str]:
    setting = str(sample.get("setting") or "")
    knowledge = "knowledge_free" if setting.startswith("kf") else "knowledge_intensive"
    history = "Verbose-Response" if setting.endswith("-v") else "Concise-Response"
    return knowledge, history


def message_to_text(message: Any) -> str:
    if not isinstance(message, dict):
        return str(message)
    role = message.get("role", "unknown")
    content = message.get("content", "")
    prefix = f"[{role}]"
    if role == "tool":
        name = message.get("name")
        tool_call_id = message.get("tool_call_id")
        meta = " ".join(
            part
            for part in (
                f"name={name}" if name else "",
                f"tool_call_id={tool_call_id}" if tool_call_id else "",
            )
            if part
        )
        prefix = f"[tool {meta}]" if meta else "[tool]"
    elif role == "assistant" and message.get("tool_calls"):
        calls = json.dumps(message.get("tool_calls"), ensure_ascii=False, separators=(",", ":"))
        return f"{prefix}\n{content}\n[assistant_tool_calls]\n{calls}"
    return f"{prefix}\n{content}"


def render_history(sample: dict[str, Any]) -> tuple[str, list[int]]:
    rendered = [
        message_to_text(message)
        for message in sample.get("messages") or []
        if not (isinstance(message, dict) and message.get("role") == "system")
    ]
    if not rendered:
        raise ExperimentError(f"Sample {sample_id(sample)} has no non-system history")
    parts: list[str] = []
    ends: list[int] = []
    cursor = 0
    for index, item in enumerate(rendered):
        if index:
            parts.append("\n\n")
            cursor += 2
        parts.append(item)
        cursor += len(item)
        ends.append(cursor)
    return "".join(parts), ends


def cursor_location(cursor: int, message_ends: list[int], total_chars: int) -> dict[str, int]:
    if cursor >= total_chars:
        return {"message_index": len(message_ends), "content_char_offset": 0}
    index = bisect.bisect_left(message_ends, cursor)
    previous_end = message_ends[index - 1] if index else 0
    separator = 2 if index else 0
    return {
        "message_index": index,
        "content_char_offset": max(0, cursor - previous_end - separator),
    }


def compaction_prompt(new_history: str, previous_summary: str = "") -> str:
    pieces = [CODEX_COMPACT_PROMPT, ""]
    if previous_summary:
        pieces.extend(["Existing checkpoint summary:", previous_summary, ""])
    pieces.extend(
        [
            "New conversation history since the checkpoint:"
            if previous_summary
            else "Conversation history to compact:",
            new_history,
            "",
            "Handoff summary:",
        ]
    )
    return "\n".join(pieces)


class ApiClient:
    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: str,
        timeout: int,
        max_call_sec: int,
        tokenizer_path: str | None = None,
        tokenizer_label: str | None = None,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_call_sec = max_call_sec
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.tokenizer_path = Path(tokenizer_path).resolve() if tokenizer_path else None
        self.tokenizer_label = tokenizer_label
        self._local_tokenizer: Any | None = None

    def tokenizer_name(self) -> str:
        if self.tokenizer_path:
            return self.tokenizer_label or f"huggingface-local:{self.tokenizer_path}"
        return "llama.cpp:/tokenize"

    def _request(self, url: str, payload: dict[str, Any], timeout: int | None = None):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        return self.opener.open(request, timeout=timeout or self.timeout)

    def tokenize(self, text: str) -> tuple[int, str]:
        if self.tokenizer_path:
            if self._local_tokenizer is None:
                if not self.tokenizer_path.exists():
                    raise ExperimentError(f"Tokenizer path does not exist: {self.tokenizer_path}")
                try:
                    from transformers import AutoTokenizer
                except ImportError as exc:
                    raise ExperimentError("Local tokenizer requires the transformers package") from exc
                try:
                    self._local_tokenizer = AutoTokenizer.from_pretrained(
                        str(self.tokenizer_path), local_files_only=True
                    )
                except Exception as exc:
                    raise ExperimentError(f"Unable to load local tokenizer from {self.tokenizer_path}: {exc}") from exc
            tokens = self._local_tokenizer.encode(text, add_special_tokens=False)
            return len(tokens), self.tokenizer_name()
        url = self.api_base.removesuffix("/v1") + "/tokenize"
        with self._request(url, {"content": text, "add_special": False}, timeout=max(self.timeout, 600)) as response:
            obj = json.loads(response.read().decode("utf-8"))
        if "tokens" in obj:
            return len(obj["tokens"]), "llama.cpp:/tokenize"
        if "count" in obj:
            return int(obj["count"]), "llama.cpp:/tokenize"
        raise ExperimentError(f"Unexpected /tokenize response keys: {list(obj)}")

    def tokenize_timed(self, text: str) -> tuple[int, str, dict[str, Any]]:
        started = time.perf_counter()
        started_at = now_iso_ms()
        tokens, tokenizer = self.tokenize(text)
        completed_at = now_iso_ms()
        return tokens, tokenizer, {
            "started_at": started_at,
            "completed_at": completed_at,
            "elapsed_sec": seconds_since(started),
            "input_chars": len(text),
            "tokens": tokens,
            "tokenizer": tokenizer,
        }

    def chat(self, prompt: str, max_tokens: int, enable_thinking: bool) -> dict[str, Any]:
        url = self.api_base + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 0.9,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        started = time.perf_counter()
        started_at = now_iso_ms()
        content: list[str] = []
        reasoning: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        response_opened_at: str | None = None
        response_open_sec: float | None = None
        first_stream_line_at: str | None = None
        first_stream_line_sec: float | None = None
        first_data_event_at: str | None = None
        first_data_event_sec: float | None = None
        first_token_at: str | None = None
        first_token: float | None = None
        first_reasoning_at: str | None = None
        first_reasoning: float | None = None
        first_content_at: str | None = None
        first_content: float | None = None
        stream_line_count = 0
        data_event_count = 0
        malformed_data_event_count = 0
        with self._request(url, payload, timeout=self.timeout) as response:
            response_opened_at = now_iso_ms()
            response_open_sec = seconds_since(started)
            for raw_line in response:
                elapsed = time.perf_counter() - started
                if elapsed > self.max_call_sec:
                    raise TimeoutError(f"Model call exceeded max_call_sec={self.max_call_sec}")
                line = raw_line.decode("utf-8", errors="replace").strip()
                stream_line_count += 1
                if first_stream_line_sec is None:
                    first_stream_line_sec = elapsed
                    first_stream_line_at = now_iso_ms()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                data_event_count += 1
                if first_data_event_sec is None:
                    first_data_event_sec = elapsed
                    first_data_event_at = now_iso_ms()
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    malformed_data_event_count += 1
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                visible = delta.get("content")
                thought = delta.get("reasoning_content") or delta.get("reasoning")
                if (visible or thought) and first_token is None:
                    first_token = elapsed
                    first_token_at = now_iso_ms()
                if thought and first_reasoning is None:
                    first_reasoning = elapsed
                    first_reasoning_at = now_iso_ms()
                if visible and first_content is None:
                    first_content = elapsed
                    first_content_at = now_iso_ms()
                if visible:
                    content.append(str(visible))
                if thought:
                    reasoning.append(str(thought))
        visible_text = re.sub(r"(?is)<think>.*?</think>|</?think>", "", "".join(content)).strip()
        completed_at = now_iso_ms()
        total_sec = seconds_since(started)
        completion_tokens = numeric_usage(usage, "completion_tokens")
        prompt_tokens = numeric_usage(usage, "prompt_tokens")
        total_tokens = numeric_usage(usage, "total_tokens")
        return {
            "content": visible_text,
            "raw_content": "".join(content),
            "reasoning": "".join(reasoning),
            "finish_reason": finish_reason,
            "usage": usage,
            "timing": {
                "schema_version": TIMING_SCHEMA_VERSION,
                "request_started_at": started_at,
                "response_opened_at": response_opened_at,
                "first_stream_line_at": first_stream_line_at,
                "first_sse_data_event_at": first_data_event_at,
                "first_stream_token_at": first_token_at,
                "first_reasoning_at": first_reasoning_at,
                "first_content_at": first_content_at,
                "stream_completed_at": completed_at,
                "response_open_sec": response_open_sec,
                "first_stream_line_sec": first_stream_line_sec,
                "first_sse_data_event_sec": first_data_event_sec,
                "ttft_sec": first_token,
                "first_stream_token_sec": first_token,
                "first_reasoning_sec": first_reasoning,
                "first_content_sec": first_content,
                "total_sec": total_sec,
                "decode_after_first_stream_token_sec": None if first_token is None else total_sec - first_token,
                "decode_after_first_reasoning_sec": None if first_reasoning is None else total_sec - first_reasoning,
                "decode_after_first_content_sec": None if first_content is None else total_sec - first_content,
                "stream_line_count": stream_line_count,
                "sse_data_event_count": data_event_count,
                "malformed_sse_data_event_count": malformed_data_event_count,
                "server_reported_prompt_tokens": prompt_tokens,
                "server_reported_completion_tokens": completion_tokens,
                "server_reported_total_tokens": total_tokens,
                "server_reported_completion_tokens_per_sec_total": rate_per_sec(completion_tokens, total_sec),
                "server_reported_completion_tokens_per_sec_after_first_stream_token": rate_per_sec(
                    completion_tokens, None if first_token is None else total_sec - first_token
                ),
                "reasoning_chars": sum(len(item) for item in reasoning),
                "content_chars": sum(len(item) for item in content),
            },
        }


def call_with_retries(
    client: ApiClient,
    prompt: str,
    max_tokens: int,
    enable_thinking: bool,
    attempts: int,
) -> dict[str, Any]:
    call_started = time.perf_counter()
    call_started_at = now_iso_ms()
    error: Exception | None = None
    failed_attempts: list[dict[str, Any]] = []
    retry_backoff_sec = 0.0
    for attempt in range(1, attempts + 1):
        attempt_started = time.perf_counter()
        attempt_started_at = now_iso_ms()
        try:
            result = client.chat(prompt, max_tokens, enable_thinking)
            if result.get("finish_reason") == "length":
                raise ExperimentError(f"finish_reason=length at max_tokens={max_tokens}")
            if not str(result.get("content") or "").strip():
                raise ExperimentError("Model returned an empty visible response")
            result["retry_timing"] = {
                "call_started_at": call_started_at,
                "call_completed_at": now_iso_ms(),
                "call_total_sec": seconds_since(call_started),
                "accepted_attempt": attempt,
                "accepted_attempt_started_at": attempt_started_at,
                "accepted_attempt_total_sec": seconds_since(attempt_started),
                "failed_attempt_count": len(failed_attempts),
                "failed_attempts": failed_attempts,
                "retry_backoff_sec": retry_backoff_sec,
            }
            return result
        except ExperimentError:
            raise
        except Exception as exc:
            error = exc
            failed_attempts.append(
                {
                    "attempt": attempt,
                    "started_at": attempt_started_at,
                    "failed_at": now_iso_ms(),
                    "elapsed_sec": seconds_since(attempt_started),
                    "error_type": type(exc).__name__,
                }
            )
            print(f"[retry] attempt={attempt}/{attempts} {type(exc).__name__}: {exc}", flush=True)
            if attempt < attempts:
                backoff = min(30, 5 * attempt)
                time.sleep(backoff)
                retry_backoff_sec += backoff
    raise ExperimentError(f"All {attempts} API attempts failed: {error}")


def find_segment_end(
    history: str,
    message_ends: list[int],
    start: int,
    build_prompt: Callable[[str], str],
    client: ApiClient,
    limit: int,
) -> tuple[int, int, dict[str, Any]]:
    selection_started = time.perf_counter()
    selection_started_at = now_iso_ms()
    tokenize_sec = 0.0
    prompt_build_sec = 0.0
    tokenize_calls = 0
    message_boundary_probe_count = 0
    char_binary_probe_count = 0

    def count_segment(segment: str, probe_kind: str) -> int:
        nonlocal tokenize_sec, prompt_build_sec, tokenize_calls, message_boundary_probe_count, char_binary_probe_count
        build_started = time.perf_counter()
        prompt = build_prompt(segment)
        prompt_build_sec += seconds_since(build_started)
        tokenize_started = time.perf_counter()
        tokens, _ = client.tokenize(prompt)
        tokenize_sec += seconds_since(tokenize_started)
        tokenize_calls += 1
        if probe_kind == "message_boundary":
            message_boundary_probe_count += 1
        elif probe_kind == "char_binary":
            char_binary_probe_count += 1
        return tokens

    def selection_timing() -> dict[str, Any]:
        return {
            "schema_version": TIMING_SCHEMA_VERSION,
            "started_at": selection_started_at,
            "completed_at": now_iso_ms(),
            "elapsed_sec": seconds_since(selection_started),
            "prompt_build_sec": prompt_build_sec,
            "tokenize_sec": tokenize_sec,
            "tokenize_call_count": tokenize_calls,
            "message_boundary_probe_count": message_boundary_probe_count,
            "char_binary_probe_count": char_binary_probe_count,
        }

    full_tokens = count_segment(history[start:], "full_history")
    if full_tokens <= limit:
        return len(history), full_tokens, selection_timing()

    boundaries = [value for value in message_ends if value > start]
    lo, hi = 0, len(boundaries)
    best_end = start
    best_tokens = count_segment("", "base")
    while lo < hi:
        mid = (lo + hi) // 2
        end = boundaries[mid]
        tokens = count_segment(history[start:end], "message_boundary")
        if tokens <= limit:
            best_end, best_tokens = end, tokens
            lo = mid + 1
        else:
            hi = mid

    upper = next((value for value in boundaries if value > best_end), len(history))
    char_lo, char_hi = best_end, upper
    while char_lo + 1 < char_hi:
        mid = (char_lo + char_hi) // 2
        tokens = count_segment(history[start:mid], "char_binary")
        if tokens <= limit:
            best_end, best_tokens = mid, tokens
            char_lo = mid
        else:
            char_hi = mid
    if best_end <= start:
        raise ExperimentError(f"No history text fits below compaction limit={limit}")
    return best_end, best_tokens, selection_timing()


def build_system_prompt(qtype: str, history_label: str) -> str:
    if qtype in {COUNT_FREQUENCY_TOOL, COUNT_CORRECTNESS_ENV}:
        return (
            "You are analyzing a guess-the-Pokemon dialogue. Full conversation history "
            "(including tool results and feedback) is provided. Answer the question based "
            "on the tool return values or environment feedback. Wrap your answer in "
            "<answer></answer>. If the answer is a number, answer in arabic numerals "
            "(e.g., 3 not three)."
        )
    if qtype == COUNT_FREQUENCY_ENV:
        return (
            "You are analyzing a guess-the-Pokemon dialogue. Full conversation history "
            "with feedback is provided.\nAnswer the question by counting occurrences of "
            "a property value across all rounds' feedback.\nWrap your final answer "
            "(a number) in <answer></answer>."
        )
    if qtype == FIND_ROUND_LARGEST_VALUE_ENV:
        return (
            "You are analyzing a guess-the-Pokemon dialogue. Full conversation history "
            "with feedback is provided.\nAnswer the question by identifying which round "
            "has the highest total base stats.\nWrap your final answer (round number) "
            "in <answer></answer>."
        )
    if qtype == WEIGHTED_SUMMATION_ENV:
        return (
            "You are analyzing a guess-the-Pokemon dialogue. Full conversation history "
            "with feedback is provided.\nCalculate the weighted scores for two rounds "
            "using this weighted rule:\n- Type: 6 points per correct item\n- Ability: "
            "5 points per correct item\n- Base Stats: 4 points per correct item\n- "
            "Evolution: 3 points per correct item\n- Generation: 2 points per correct "
            "item\n- Other sections: 1 point per correct item\nExample: If a round "
            "has Type correct (6) + 2 Abilities correct (5+5) + 1 Evolution correct "
            "(3), score = 6+5+5+3 = 19.\nThen compute the absolute difference between "
            "the two rounds' scores.\nWrap your final answer (difference value) in "
            "<answer></answer>."
        )
    if qtype == FIND_DUPLICATES_TOOL:
        return (
            "You are analyzing a guess-the-Pokemon dialogue. Full conversation history "
            "is provided.\nAnswer the question with yes/no or true/false based on whether "
            "a Pokemon appears in both tool results.\nWrap your final answer in "
            "<answer></answer>."
        )
    if qtype == FIND_TARGET_OFFSETS_TOOL:
        return (
            "You are analyzing a guess-the-Pokemon dialogue. Full conversation history "
            "is provided.\nAnswer the question by identifying the two Pokemon names in "
            "order.\nFormat your answer as: <answer>Pokemon1 and Pokemon2</answer>"
        )
    if qtype == INTERSECTION and history_label == "Verbose-Response":
        return (
            "You are reviewing a guess-the-Pokemon dialogue. Full history messages "
            "(including tool results) are provided; infer the intersection list for the "
            "target round's tool call. Each round is defined as: user guess -> optional "
            "tool call -> feedback. The first round has no tool call; the first tool call "
            "appears after the user's second guess (called round 2), and so on. Return "
            "only the intersection as a comma-separated list or JSON array. Do not call "
            "any tools. Wrap the final list in <answer></answer>."
        )
    if qtype == INTERSECTION:
        return (
            "You are an expert analyst for a deductive reasoning game. The full "
            "conversation history with system feedback is provided.\nYour task is to "
            "analyze the logical progression and constraints revealed throughout the "
            "dialogue to deduce the hidden target Pokemon.\nThe correct answer must be "
            "logically consistent with the entire history of feedback.\nReturn only the "
            "Pokemon name. Do not call any tools. Wrap your final answer in "
            "<answer></answer>."
        )
    return (
        "You are analyzing a guess-the-Pokemon dialogue. Full conversation history is "
        "provided. Answer the question and wrap your final answer in <answer></answer>."
    )


def final_answer_prompt(sample: dict[str, Any], summary: str, tail: str) -> str:
    _, history_label = knowledge_history_labels(sample)
    question = str(sample.get("question") or "")
    return (
        f"{build_system_prompt(question_type(sample), history_label)}\n\n"
        "Checkpoint summary of earlier history:\n"
        f"{summary}\n\n"
        "Uncompressed recent history since the checkpoint:\n"
        f"{tail}\n\n"
        f"Question:\n{question}\n\n"
        "Do not explain and do not repeat the supplied history.\n\n"
        "Answer:"
    )


def _extract_answer_tag(text: str) -> str | None:
    matches = re.findall(r"<answer>(.*?)</answer>", text or "", flags=re.DOTALL | re.IGNORECASE)
    return matches[-1].strip() if matches else None


def parse_number(text: str) -> int | None:
    inner = _extract_answer_tag(text)
    if inner is None:
        return None
    for candidate in reversed(re.findall(r"-?\d[\d,]*(?:\.\d+)?", inner)):
        try:
            return int(float(candidate.replace(",", "")))
        except ValueError:
            pass
    return None


def normalize_name(value: Any) -> str:
    return re.sub(r"[\s\-_'.\"]", "", str(value or "").lower())


def parse_boolean(text: str) -> bool | None:
    inner = _extract_answer_tag(text)
    if inner is None:
        return None
    lower = inner.lower()
    if re.search(r"\b(no|false|not|none|neither)\b", lower):
        return False
    if re.search(r"\b(yes|true|contain|appear|both)\b", lower):
        return True
    return None


def parse_list(text: str) -> list[str]:
    inner = _extract_answer_tag(text)
    if inner is None:
        return []
    stripped = inner.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            value = ast.literal_eval(stripped)
            if isinstance(value, list):
                return [str(item).strip() for item in value if str(item).strip()]
        except (SyntaxError, ValueError):
            pass
    normalized = re.sub(r"(?i)\band\b|[\n;|]", ",", stripped)
    return [part.strip() for part in normalized.split(",") if part.strip()]


def to_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    return int(float(match.group(0))) if match else None


def evaluate_response(sample: dict[str, Any], response: str) -> dict[str, Any]:
    qtype = question_type(sample)
    _, history_label = knowledge_history_labels(sample)
    reference = sample.get("answer")
    prediction: Any = None
    metric = "accuracy"
    score = 0.0
    numeric = {
        COUNT_FREQUENCY_TOOL,
        COUNT_CORRECTNESS_ENV,
        COUNT_FREQUENCY_ENV,
        FIND_ROUND_LARGEST_VALUE_ENV,
        WEIGHTED_SUMMATION_ENV,
    }
    if qtype in numeric:
        prediction = parse_number(response)
        score = float(prediction is not None and prediction == to_number(reference))
    elif qtype == FIND_DUPLICATES_TOOL:
        prediction = parse_boolean(response)
        ref = reference if isinstance(reference, bool) else str(reference).lower() in {"yes", "true", "1"}
        score = float(prediction is not None and prediction == ref)
    elif qtype == FIND_TARGET_OFFSETS_TOOL:
        prediction = parse_list(response)
        ref = reference if isinstance(reference, list) else parse_list(f"<answer>{reference}</answer>")
        pred_norm = [normalize_name(item) for item in prediction]
        ref_norm = [normalize_name(item) for item in ref]
        score = 1.0 if len(pred_norm) >= 2 and pred_norm[:2] == ref_norm[:2] else 0.5 if pred_norm and ref_norm and pred_norm[0] == ref_norm[0] else 0.0
    elif qtype == INTERSECTION and history_label == "Verbose-Response":
        metric = "f1"
        prediction = parse_list(response)
        ref = reference if isinstance(reference, list) else [item for item in re.split(r"[,\s]+", str(reference or "")) if item]
        pred_set = set(prediction)
        ref_set = {str(item) for item in ref}
        if not pred_set and not ref_set:
            score = 1.0
        elif pred_set and ref_set:
            overlap = len(pred_set & ref_set)
            precision = overlap / len(pred_set)
            recall = overlap / len(ref_set)
            score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    elif qtype == INTERSECTION:
        prediction = _extract_answer_tag(response)
        score = float(bool(prediction) and normalize_name(prediction) == normalize_name(reference))
    return {
        "metric": metric,
        "score": score,
        "correct": score == 1.0,
        "prediction": prediction,
        "reference": reference,
        "question_type": qtype,
    }


def output_paths(root: Path) -> dict[str, Path]:
    return {
        "events": root / "status" / "events.jsonl",
        "terminal": root / "status" / "terminal.jsonl",
        "batch_failures": root / "status" / "batch_failures.json",
        "answers": root / "answers" / "compact_only.answers.jsonl",
        "eval": root / "eval" / "compact_only.eval.jsonl",
        "manifest": root / "manifests" / "compact_only.manifest.jsonl",
        "reuse": root / "reuse" / "compact_states.jsonl",
        "scan": root / "scan" / "full_prompt_tokens.jsonl",
        "scan_summary": root / "scan" / "longest.json",
        "validation": root / "summary" / "validation_report.json",
        "run_config": root / "summary" / "run_config.json",
        "batch_report": root / "summary" / "batch_report.json",
        "summary_tail": root / "contexts" / "summary_plus_tail.jsonl",
    }


def base_row(sample: dict[str, Any], dataset_index: int, total: int) -> dict[str, Any]:
    return {
        "stable_sample_id": sample_id(sample),
        "dataset_index": int(sample.get("dataset_index") or dataset_index),
        "total": total,
        "official_id": sample.get("id"),
        "sample_id": sample.get("sample_id"),
        "setting": sample.get("setting"),
        "question_type": question_type(sample),
        "task_type": sample.get("task_type"),
        "source_path": sample.get("source_path"),
        "source_line_index": sample.get("source_line_index"),
        "length_bucket": sample.get("length_bucket"),
    }


def final_summary_key() -> str:
    return f"round{COMPRESSION_ROUNDS}_summary"


def final_summary_sha256_key() -> str:
    return f"round{COMPRESSION_ROUNDS}_summary_sha256"


def final_summary_tokens_key() -> str:
    return f"round{COMPRESSION_ROUNDS}_summary_tokens"


def final_prompt_config_name() -> str:
    return f"summary{COMPRESSION_ROUNDS}_plus_uncompressed_tail_plus_question"


def final_prompt_mode_name() -> str:
    return f"compact_only_summary{COMPRESSION_ROUNDS}_plus_tail_plus_question"


def build_summary_tail_context(summary: str, tail: str) -> str:
    context = f"Checkpoint summary of earlier history:\n{summary}"
    if tail:
        context += f"\n\nUncompressed history outside the compaction window:\n{tail}"
    return context


def reusable_summary(compact_state: dict[str, Any]) -> str:
    return str(
        compact_state.get("final_summary")
        or compact_state.get(final_summary_key())
        or compact_state.get("round2_summary")
        or ""
    )


def reusable_summary_sha256(compact_state: dict[str, Any]) -> str:
    return str(
        compact_state.get("final_summary_sha256")
        or compact_state.get(final_summary_sha256_key())
        or compact_state.get("round2_summary_sha256")
        or ""
    )


def method_config() -> dict[str, Any]:
    return {
        "method": METHOD_NAME,
        "context_window": CONTEXT_WINDOW,
        "compaction_input_limit": COMPACTION_INPUT_LIMIT,
        "summary_max_tokens": SUMMARY_MAX_TOKENS,
        "answer_max_tokens": ANSWER_MAX_TOKENS,
        "context_safety_margin": CONTEXT_SAFETY_MARGIN,
        "compression_rounds": COMPRESSION_ROUNDS,
        "carry_token_limit": CARRY_TOKEN_LIMIT,
        "compact_thinking_enabled": True,
        "compact_thinking_budget_tokens": COMPACT_THINKING_BUDGET,
        "final_answer_thinking_budget_tokens": None,
        "compact_prompt_source": "openai_codex_checkpoint_compact_prompt",
        "compact_prompt_version": COMPACT_PROMPT_VERSION,
        "compact_prompt_sha256": sha256_text(CODEX_COMPACT_PROMPT),
        "compact_prompt_question": False,
        "compact_prompt_retrieval": False,
        "final_prompt": final_prompt_config_name(),
        **METHOD_CONFIG_EXTRA,
    }


def method_config_sha256() -> str:
    return sha256_text(canonical_json(method_config()))


def requested_thinking_budget(enabled: bool, budget: int | None) -> int | None:
    return budget if enabled else 0


def resolve_api_key(args: argparse.Namespace) -> str:
    api_key_file = getattr(args, "api_key_file", None)
    if api_key_file:
        path = Path(api_key_file).resolve()
        try:
            api_key = path.read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            raise ExperimentError(f"Unable to read API key file: {path}") from exc
        if not api_key:
            raise ExperimentError(f"API key file is empty: {path}")
        return api_key
    api_key = str(args.api_key or "").strip()
    if not api_key:
        raise ExperimentError("API key is empty")
    return api_key


def write_run_config(root: Path, args: argparse.Namespace, sample_count: int) -> None:
    path = output_paths(root)["run_config"]
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    write_json_atomic(
        path,
        {
            **existing,
            **method_config(),
            "method_config_sha256": method_config_sha256(),
            "last_command": args.command,
            "model": args.model,
            "api_base": args.api_base,
            "api_key_source": "file" if args.api_key_file else "argument_or_default",
            "tokenizer_path": str(Path(args.tokenizer_path).resolve()) if args.tokenizer_path else None,
            "tokenizer_label": args.tokenizer_label,
            "dataset_path": str(Path(args.dataset_path).resolve()),
            "sample_count": sample_count,
            "sample_order": SAMPLE_ORDER,
            "enable_thinking": not args.disable_thinking,
            "compact_thinking_budget_tokens": requested_thinking_budget(
                not args.disable_thinking, COMPACT_THINKING_BUDGET
            ),
            "answer_stage_thinking_budget_tokens": requested_thinking_budget(
                not args.disable_thinking, ANSWER_THINKING_BUDGET
            ),
            "thinking_budget_enforced_by": THINKING_BUDGET_ENFORCED_BY if not args.disable_thinking else None,
            "timing_schema_version": TIMING_SCHEMA_VERSION,
            "timing_schema": {
                "model_call": "request/response/stream token milestones plus server usage-derived token rates",
                "round": "carry tokenization, segment selection, prompt build, model call, output tokenization, persistence and JSONL append",
                "answer": "prompt build/tokenization, model call, evaluator, persistence and JSONL append",
                "sample": "one process invocation, including resumed checkpoints when applicable",
            },
            "started_at": existing.get("started_at") or now_iso(),
            "updated_at": now_iso(),
        },
    )


def scan_longest(samples: list[dict[str, Any]], root: Path, client: ApiClient) -> dict[str, Any]:
    paths = output_paths(root)
    existing = {str(row.get("stable_sample_id")): row for row in read_jsonl(paths["scan"])}
    for index, sample in enumerate(samples, 1):
        sid = sample_id(sample)
        if sid in existing:
            continue
        history, _ = render_history(sample)
        prompt = compaction_prompt(history)
        tokens, tokenizer = client.tokenize(prompt)
        row = {
            **base_row(sample, index, len(samples)),
            "full_history_chars": len(history),
            "full_codex_prompt_tokens": tokens,
            "prompt_tokenizer": tokenizer,
            "prompt_sha256": sha256_text(prompt),
            "scanned_at": now_iso(),
        }
        append_jsonl(paths["scan"], row)
        existing[sid] = row
        print(f"[scan] {index}/{len(samples)} tokens={tokens} sid={sid}", flush=True)
    if len(existing) != len(samples):
        raise ExperimentError(f"Scan rows={len(existing)} dataset rows={len(samples)}")
    longest = max(existing.values(), key=lambda row: (int(row["full_codex_prompt_tokens"]), int(row["dataset_index"])))
    summary = {"dataset_rows": len(samples), "longest": longest, "completed_at": now_iso()}
    write_json_atomic(paths["scan_summary"], summary)
    return summary


def checkpoint_path(root: Path, sid: str) -> Path:
    return root / "checkpoints" / f"{sid}.json"


def load_checkpoint(root: Path, sample: dict[str, Any], history: str) -> dict[str, Any]:
    path = checkpoint_path(root, sample_id(sample))
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("method") != METHOD_NAME or state.get("method_config_sha256") != method_config_sha256():
            raise ExperimentError(f"Checkpoint method/config mismatch; use a fresh output root: {path}")
        if state.get("history_sha256") != sha256_text(history):
            raise ExperimentError(f"Checkpoint history hash mismatch: {path}")
        if state.get("question_sha256") != sha256_text(str(sample.get("question") or "")):
            raise ExperimentError(f"Checkpoint question hash mismatch: {path}")
        return state
    return {
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(),
        "stable_sample_id": sample_id(sample),
        "history_sha256": sha256_text(history),
        "history_chars": len(history),
        "question_sha256": sha256_text(str(sample.get("question") or "")),
        "rounds": {},
        "compact_state": None,
        "final": None,
        "created_at": now_iso(),
    }


def save_checkpoint(root: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = now_iso()
    write_json_atomic(checkpoint_path(root, str(state["stable_sample_id"])), state)


def ensure_compacted(
    sample: dict[str, Any],
    dataset_index: int,
    total: int,
    root: Path,
    client: ApiClient,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], str, list[int]]:
    sid = sample_id(sample)
    history, message_ends = render_history(sample)
    state = load_checkpoint(root, sample, history)
    base = base_row(sample, dataset_index, total)
    cursor = 0
    previous_summary = ""

    for round_index in range(1, COMPRESSION_ROUNDS + 1):
        key = str(round_index)
        record = state["rounds"].get(key)
        if record:
            if int(record.get("cursor_before", -1)) != cursor:
                raise ExperimentError(f"Round {round_index} cursor chain mismatch for {sid}")
            if record.get("prompt_mode") != "codex_compact_no_question":
                raise ExperimentError(f"Round {round_index} prompt mode mismatch for {sid}")
            if record.get("question_seen") is not False or record.get("retrieval_seen") is not False:
                raise ExperimentError(f"Round {round_index} leaked question/RAG for {sid}")
            cursor = int(record["cursor_after"])
            previous_summary = str(record.get("summary") or "")
            if not previous_summary:
                raise ExperimentError(f"Round {round_index} has empty summary for {sid}")
            print(f"[resume] sid={sid} round={round_index} cursor={cursor}", flush=True)
            continue

        round_started = time.perf_counter()
        round_started_at = now_iso_ms()
        prompt_builder = lambda segment, summary=previous_summary: compaction_prompt(segment, summary)
        carry_prompt_started = time.perf_counter()
        carry_prompt = prompt_builder("")
        carry_prompt_build_sec = seconds_since(carry_prompt_started)
        carry_tokens, carry_tokenizer, carry_tokenize_timing = client.tokenize_timed(carry_prompt)
        if carry_tokens > CARRY_TOKEN_LIMIT:
            raise ExperimentError(f"carry_overflow round={round_index} tokens={carry_tokens}")
        cursor_before = cursor
        cursor_after, prompt_tokens, segment_selection_timing = find_segment_end(
            history,
            message_ends,
            cursor,
            prompt_builder,
            client,
            COMPACTION_INPUT_LIMIT,
        )
        final_prompt_started = time.perf_counter()
        prompt = prompt_builder(history[cursor:cursor_after])
        final_prompt_build_sec = seconds_since(final_prompt_started)
        request_max = min(
            SUMMARY_MAX_TOKENS,
            CONTEXT_WINDOW - prompt_tokens - CONTEXT_SAFETY_MARGIN - API_TEMPLATE_TOKEN_OVERHEAD,
        )
        if request_max != SUMMARY_MAX_TOKENS:
            raise ExperimentError(f"Summary output budget reduced to {request_max}")
        print(
            f"[summary] sid={sid} round={round_index} carry={carry_tokens} "
            f"prompt={prompt_tokens} chars={cursor_before}:{cursor_after}",
            flush=True,
        )
        result = call_with_retries(client, prompt, request_max, not args.disable_thinking, args.attempts)
        previous_summary = str(result["content"])
        summary_tokens, summary_tokenizer, summary_output_tokenize_timing = client.tokenize_timed(previous_summary)
        round_model_completed_at = now_iso_ms()
        record = {
            "timing_schema_version": TIMING_SCHEMA_VERSION,
            "round_index": round_index,
            "cursor_before": cursor_before,
            "cursor_after": cursor_after,
            "cursor_before_location": cursor_location(cursor_before, message_ends, len(history)),
            "cursor_after_location": cursor_location(cursor_after, message_ends, len(history)),
            "new_history_chars": cursor_after - cursor_before,
            "new_history_sha256": sha256_text(history[cursor_before:cursor_after]),
            "carry_tokens": carry_tokens,
            "prompt_tokens": prompt_tokens,
            "prompt_tokenizer": carry_tokenizer,
            "prompt_sha256": sha256_text(prompt),
            "prompt_mode": "codex_compact_no_question",
            "question_seen": False,
            "retrieval_seen": False,
            "summary": previous_summary,
            "summary_sha256": sha256_text(previous_summary),
            "summary_tokens": summary_tokens,
            "summary_tokenizer": summary_tokenizer,
            "summary_max_tokens_requested": request_max,
            "thinking_enabled": not args.disable_thinking,
            "thinking_budget_tokens": requested_thinking_budget(
                not args.disable_thinking, COMPACT_THINKING_BUDGET
            ),
            "summary_finish_reason": result.get("finish_reason"),
            "summary_usage": result.get("usage"),
            "summary_timing": result.get("timing"),
            "summary_retry_timing": result.get("retry_timing"),
            "round_timing": {
                "schema_version": TIMING_SCHEMA_VERSION,
                "round_started_at": round_started_at,
                "carry_prompt_build_sec": carry_prompt_build_sec,
                "carry_tokenize": carry_tokenize_timing,
                "segment_selection": segment_selection_timing,
                "final_prompt_build_sec": final_prompt_build_sec,
                "model_call_completed_at": round_model_completed_at,
                "summary_output_tokenize": summary_output_tokenize_timing,
                "pre_persist_completed_at": now_iso_ms(),
                "pre_persist_end_to_end_sec": seconds_since(round_started),
            },
            "reasoning": result.get("reasoning") if args.save_reasoning else None,
            "completed_at": now_iso_ms(),
        }
        state["rounds"][key] = record
        cursor = cursor_after
        checkpoint_started = time.perf_counter()
        checkpoint_started_at = now_iso_ms()
        save_checkpoint(root, state)
        record["round_timing"]["checkpoint_first_write_started_at"] = checkpoint_started_at
        record["round_timing"]["checkpoint_first_write_completed_at"] = now_iso_ms()
        record["round_timing"]["checkpoint_first_write_sec"] = seconds_since(checkpoint_started)
        summary_row = {
            **base,
            **{key: value for key, value in record.items() if key not in {"summary", "reasoning"}},
            "compact_summary": previous_summary,
        }
        summary_append_started = time.perf_counter()
        append_once(
            root / "rounds" / f"round{round_index}.summaries.jsonl",
            summary_row,
            ("stable_sample_id", "round_index"),
        )
        record["round_timing"]["summary_jsonl_upsert_sec"] = seconds_since(summary_append_started)
        event_append_started = time.perf_counter()
        append_jsonl(
            output_paths(root)["events"],
            {
                **base,
                "round_index": round_index,
                "status": "summarized",
                "time": now_iso_ms(),
                "timing_schema_version": TIMING_SCHEMA_VERSION,
            },
        )
        record["round_timing"]["event_jsonl_append_sec"] = seconds_since(event_append_started)
        record["round_timing"]["round_completed_at"] = now_iso_ms()
        record["round_timing"]["round_end_to_end_sec"] = seconds_since(round_started)
        save_checkpoint(root, state)

    tail = history[cursor:]
    final_round = state["rounds"][str(COMPRESSION_ROUNDS)]
    compact_state = {
        **base,
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(),
        "timing_schema_version": TIMING_SCHEMA_VERSION,
        "history_chars": len(history),
        "history_sha256": sha256_text(history),
        "question_sha256": sha256_text(str(sample.get("question") or "")),
        "round_count": COMPRESSION_ROUNDS,
        "final_summary_round": COMPRESSION_ROUNDS,
        "final_summary": previous_summary,
        "final_summary_sha256": sha256_text(previous_summary),
        "final_summary_tokens": final_round["summary_tokens"],
        final_summary_key(): previous_summary,
        final_summary_sha256_key(): sha256_text(previous_summary),
        final_summary_tokens_key(): final_round["summary_tokens"],
        "compacted_cursor": cursor,
        "compacted_prefix_sha256": sha256_text(history[:cursor]),
        "tail_chars": len(tail),
        "tail_sha256": sha256_text(tail),
        "question_seen_during_compaction": False,
        "retrieval_seen_during_compaction": False,
        "reconstruct_tail_from_dataset": True,
        "completed_at": now_iso_ms(),
    }
    if COMPRESSION_ROUNDS >= 1:
        compact_state["round1_summary_sha256"] = state["rounds"]["1"]["summary_sha256"]
    if COMPRESSION_ROUNDS == 2:
        compact_state["round2_summary"] = previous_summary
        compact_state["round2_summary_sha256"] = sha256_text(previous_summary)
        compact_state["round2_summary_tokens"] = final_round["summary_tokens"]
    state["compact_state"] = compact_state
    save_checkpoint(root, state)
    append_once(output_paths(root)["reuse"], compact_state, ("stable_sample_id",))
    if MATERIALIZE_SUMMARY_TAIL:
        tail_tokens, tail_tokenizer, tail_tokenize_timing = client.tokenize_timed(tail)
        combined_context = build_summary_tail_context(previous_summary, tail)
        combined_tokens, combined_tokenizer, combined_tokenize_timing = client.tokenize_timed(combined_context)
        artifact = {
            **base,
            "method": METHOD_NAME,
            "method_config_sha256": method_config_sha256(),
            "context_format": SUMMARY_TAIL_CONTEXT_VERSION,
            "summary": previous_summary,
            "summary_sha256": sha256_text(previous_summary),
            "summary_chars": len(previous_summary),
            "summary_tokens": final_round["summary_tokens"],
            "summary_tokenizer": final_round["summary_tokenizer"],
            "tail": tail,
            "tail_sha256": sha256_text(tail),
            "tail_chars": len(tail),
            "tail_tokens": tail_tokens,
            "tail_tokenizer": tail_tokenizer,
            "tail_present": bool(tail),
            "combined_context": combined_context,
            "combined_context_sha256": sha256_text(combined_context),
            "combined_context_chars": len(combined_context),
            "combined_context_tokens": combined_tokens,
            "combined_context_tokenizer": combined_tokenizer,
            "compacted_cursor": cursor,
            "compacted_cursor_location": cursor_location(cursor, message_ends, len(history)),
            "history_chars": len(history),
            "history_sha256": sha256_text(history),
            "summary_usage": final_round.get("summary_usage"),
            "summary_timing": final_round.get("summary_timing"),
            "tail_tokenize_timing": tail_tokenize_timing,
            "combined_context_tokenize_timing": combined_tokenize_timing,
            "materialized_at": now_iso_ms(),
        }
        append_once(output_paths(root)["summary_tail"], artifact, ("stable_sample_id",))
    return state, history, message_ends


def answer_compact_only(
    sample: dict[str, Any],
    dataset_index: int,
    total: int,
    root: Path,
    client: ApiClient,
    state: dict[str, Any],
    history: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if state.get("final"):
        return state
    answer_started = time.perf_counter()
    answer_started_at = now_iso_ms()
    base = base_row(sample, dataset_index, total)
    compact_state = state.get("compact_state") or {}
    cursor = int(compact_state.get("compacted_cursor") or 0)
    tail = history[cursor:]
    summary = reusable_summary(compact_state)
    if not summary:
        raise ExperimentError(f"Missing reusable summary for {sample_id(sample)}")
    if compact_state.get("tail_sha256") != sha256_text(tail):
        raise ExperimentError(f"Tail provenance mismatch for {sample_id(sample)}")
    final_summary_sha = reusable_summary_sha256(compact_state)
    if not final_summary_sha:
        raise ExperimentError(f"Missing reusable summary sha256 for {sample_id(sample)}")
    prompt_build_started = time.perf_counter()
    prompt = final_answer_prompt(sample, summary, tail)
    prompt_build_sec = seconds_since(prompt_build_started)
    prompt_tokens, prompt_tokenizer, prompt_tokenize_timing = client.tokenize_timed(prompt)
    request_max = min(
        ANSWER_MAX_TOKENS,
        CONTEXT_WINDOW - prompt_tokens - CONTEXT_SAFETY_MARGIN - API_TEMPLATE_TOKEN_OVERHEAD,
    )
    if request_max != ANSWER_MAX_TOKENS:
        raise ExperimentError(f"Final answer output budget reduced to {request_max}")
    print(f"[answer] sid={sample_id(sample)} prompt={prompt_tokens} tail_chars={len(tail)}", flush=True)
    result = call_with_retries(client, prompt, request_max, not args.disable_thinking, args.attempts)
    evaluation_started = time.perf_counter()
    evaluation_started_at = now_iso_ms()
    evaluation = evaluate_response(sample, str(result["content"]))
    evaluation_completed_at = now_iso_ms()
    answer_workflow_timing = {
        "schema_version": TIMING_SCHEMA_VERSION,
        "answer_started_at": answer_started_at,
        "prompt_build_sec": prompt_build_sec,
        "prompt_tokenize": prompt_tokenize_timing,
        "model_call_completed_at": now_iso_ms(),
        "evaluation_started_at": evaluation_started_at,
        "evaluation_completed_at": evaluation_completed_at,
        "evaluation_sec": seconds_since(evaluation_started),
        "pre_persist_completed_at": now_iso_ms(),
        "pre_persist_end_to_end_sec": seconds_since(answer_started),
    }
    state["final"] = {
        "timing_schema_version": TIMING_SCHEMA_VERSION,
        "prompt_mode": final_prompt_mode_name(),
        "thinking_enabled": not args.disable_thinking,
        "thinking_budget_tokens": requested_thinking_budget(not args.disable_thinking, ANSWER_THINKING_BUDGET),
        "thinking_budget_enforced_by": THINKING_BUDGET_ENFORCED_BY if not args.disable_thinking else None,
        "prompt_tokens": prompt_tokens,
        "prompt_tokenizer": prompt_tokenizer,
        "prompt_sha256": sha256_text(prompt),
        "answer": result["content"],
        "answer_sha256": sha256_text(str(result["content"])),
        "answer_max_tokens_requested": request_max,
        "answer_finish_reason": result.get("finish_reason"),
        "answer_usage": result.get("usage"),
        "answer_timing": result.get("timing"),
        "answer_retry_timing": result.get("retry_timing"),
        "answer_workflow_timing": answer_workflow_timing,
        "reasoning": result.get("reasoning") if args.save_reasoning else None,
        "tail_cursor_start": cursor,
        "tail_chars": len(tail),
        "tail_sha256": sha256_text(tail),
        "evaluation": evaluation,
        "answered_at": now_iso_ms(),
    }
    checkpoint_started = time.perf_counter()
    checkpoint_started_at = now_iso_ms()
    save_checkpoint(root, state)
    answer_workflow_timing["checkpoint_first_write_started_at"] = checkpoint_started_at
    answer_workflow_timing["checkpoint_first_write_completed_at"] = now_iso_ms()
    answer_workflow_timing["checkpoint_first_write_sec"] = seconds_since(checkpoint_started)
    answer_row = {
        **base,
        **{key: value for key, value in state["final"].items() if key not in {"evaluation", "reasoning"}},
    }
    answer_append_started = time.perf_counter()
    append_once(output_paths(root)["answers"], answer_row, ("stable_sample_id",))
    answer_workflow_timing["answer_jsonl_upsert_sec"] = seconds_since(answer_append_started)
    eval_append_started = time.perf_counter()
    append_once(output_paths(root)["eval"], {**base, **evaluation}, ("stable_sample_id",))
    answer_workflow_timing["eval_jsonl_upsert_sec"] = seconds_since(eval_append_started)
    manifest = {
        **base,
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(),
        "timing_schema_version": TIMING_SCHEMA_VERSION,
        "history_chars": len(history),
        "history_sha256": sha256_text(history),
        "compact_round_count": COMPRESSION_ROUNDS,
        "compacted_cursor": cursor,
        "tail_chars": len(tail),
        "final_summary_round": COMPRESSION_ROUNDS,
        "final_summary_sha256": final_summary_sha,
        final_summary_sha256_key(): compact_state.get(final_summary_sha256_key()) or final_summary_sha,
        "completed_at": now_iso_ms(),
    }
    manifest_append_started = time.perf_counter()
    append_once(output_paths(root)["manifest"], manifest, ("stable_sample_id",))
    answer_workflow_timing["manifest_jsonl_upsert_sec"] = seconds_since(manifest_append_started)
    terminal_append_started = time.perf_counter()
    append_jsonl(
        output_paths(root)["terminal"],
        {**base, "status": "completed", "time": now_iso_ms(), "timing_schema_version": TIMING_SCHEMA_VERSION},
    )
    answer_workflow_timing["terminal_jsonl_append_sec"] = seconds_since(terminal_append_started)
    answer_workflow_timing["answer_completed_at"] = now_iso_ms()
    answer_workflow_timing["answer_end_to_end_sec"] = seconds_since(answer_started)
    save_checkpoint(root, state)
    return state


def process_sample(
    sample: dict[str, Any],
    dataset_index: int,
    total: int,
    root: Path,
    client: ApiClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    base = base_row(sample, dataset_index, total)
    invocation_started = time.perf_counter()
    invocation_started_at = now_iso_ms()
    append_jsonl(
        output_paths(root)["events"],
        {**base, "status": "sample_started", "time": invocation_started_at, "timing_schema_version": TIMING_SCHEMA_VERSION},
    )
    state, history, _ = ensure_compacted(sample, dataset_index, total, root, client, args)
    final_was_already_complete = bool(state.get("final"))
    state = answer_compact_only(sample, dataset_index, total, root, client, state, history, args)
    state["last_sample_invocation_timing"] = {
        "schema_version": TIMING_SCHEMA_VERSION,
        "invocation_started_at": invocation_started_at,
        "invocation_completed_at": now_iso_ms(),
        "invocation_total_sec": seconds_since(invocation_started),
        "final_was_already_complete": final_was_already_complete,
    }
    save_checkpoint(root, state)
    return state


def process_compaction_only(
    sample: dict[str, Any],
    dataset_index: int,
    total: int,
    root: Path,
    client: ApiClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run only the two bounded-thinking checkpoint compactions."""
    base = base_row(sample, dataset_index, total)
    invocation_started = time.perf_counter()
    invocation_started_at = now_iso_ms()
    append_jsonl(
        output_paths(root)["events"],
        {
            **base,
            "status": "compact_only_started",
            "time": invocation_started_at,
            "timing_schema_version": TIMING_SCHEMA_VERSION,
            "thinking_budget_tokens": requested_thinking_budget(not args.disable_thinking, COMPACT_THINKING_BUDGET),
        },
    )
    state, _, _ = ensure_compacted(sample, dataset_index, total, root, client, args)
    state["last_compaction_invocation_timing"] = {
        "schema_version": TIMING_SCHEMA_VERSION,
        "invocation_started_at": invocation_started_at,
        "invocation_completed_at": now_iso_ms(),
        "invocation_total_sec": seconds_since(invocation_started),
        "thinking_budget_tokens": requested_thinking_budget(not args.disable_thinking, COMPACT_THINKING_BUDGET),
    }
    save_checkpoint(root, state)
    return state


def load_completed_compaction(sample: dict[str, Any], root: Path) -> tuple[dict[str, Any], str]:
    """Load a complete compact state without issuing a compaction request."""
    sid = sample_id(sample)
    history, _ = render_history(sample)
    state = load_checkpoint(root, sample, history)
    cursor = 0
    for round_index in range(1, COMPRESSION_ROUNDS + 1):
        record = (state.get("rounds") or {}).get(str(round_index)) or {}
        if int(record.get("cursor_before", -1)) != cursor:
            raise ExperimentError(f"Round {round_index} cursor chain mismatch for {sid}")
        if record.get("summary_finish_reason") == "length" or not record.get("summary"):
            raise ExperimentError(f"Round {round_index} is not a complete summary for {sid}")
        if record.get("prompt_mode") != "codex_compact_no_question":
            raise ExperimentError(f"Round {round_index} prompt mode mismatch for {sid}")
        cursor = int(record.get("cursor_after") or 0)
    compact_state = state.get("compact_state") or {}
    tail = history[cursor:]
    if int(compact_state.get("compacted_cursor") or -1) != cursor:
        raise ExperimentError(f"Reusable compact cursor mismatch for {sid}")
    if compact_state.get("tail_sha256") != sha256_text(tail):
        raise ExperimentError(f"Reusable compact tail provenance mismatch for {sid}")
    if not reusable_summary(compact_state):
        raise ExperimentError(f"Missing reusable summary for {sid}")
    return state, history


def process_answer_only(
    sample: dict[str, Any],
    dataset_index: int,
    total: int,
    root: Path,
    client: ApiClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Generate only the final answer from previously completed compact states."""
    base = base_row(sample, dataset_index, total)
    invocation_started = time.perf_counter()
    invocation_started_at = now_iso_ms()
    append_jsonl(
        output_paths(root)["events"],
        {
            **base,
            "status": "answer_only_started",
            "time": invocation_started_at,
            "timing_schema_version": TIMING_SCHEMA_VERSION,
        },
    )
    state, history = load_completed_compaction(sample, root)
    final_was_already_complete = bool(state.get("final"))
    state = answer_compact_only(sample, dataset_index, total, root, client, state, history, args)
    state["last_answer_invocation_timing"] = {
        "schema_version": TIMING_SCHEMA_VERSION,
        "invocation_started_at": invocation_started_at,
        "invocation_completed_at": now_iso_ms(),
        "invocation_total_sec": seconds_since(invocation_started),
        "final_was_already_complete": final_was_already_complete,
        "thinking_budget_tokens": None,
    }
    save_checkpoint(root, state)
    return state


def validate_output(
    samples: list[dict[str, Any]], root: Path, expected_ids: set[str], require_final: bool = True
) -> dict[str, Any]:
    failures: list[str] = []
    checked = 0
    reuse_map = {str(row.get("stable_sample_id")): row for row in read_jsonl(output_paths(root)["reuse"])}
    summary_tail_map = (
        {str(row.get("stable_sample_id")): row for row in read_jsonl(output_paths(root)["summary_tail"])}
        if MATERIALIZE_SUMMARY_TAIL
        else {}
    )
    for sample in samples:
        sid = sample_id(sample)
        if sid not in expected_ids:
            continue
        history, _ = render_history(sample)
        path = checkpoint_path(root, sid)
        if not path.exists():
            failures.append(f"{sid}: missing checkpoint")
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        checked += 1
        if state.get("method") != METHOD_NAME or state.get("method_config_sha256") != method_config_sha256():
            failures.append(f"{sid}: method/config mismatch")
            continue
        if len(state.get("rounds") or {}) != COMPRESSION_ROUNDS:
            failures.append(f"{sid}: compact round count")
            continue
        cursor = 0
        for round_index in range(1, COMPRESSION_ROUNDS + 1):
            record = state["rounds"].get(str(round_index)) or {}
            if int(record.get("cursor_before", -1)) != cursor:
                failures.append(f"{sid}: round {round_index} cursor chain")
            cursor = int(record.get("cursor_after") or 0)
            if record.get("prompt_mode") != "codex_compact_no_question":
                failures.append(f"{sid}: round {round_index} prompt mode")
            if record.get("question_seen") is not False or record.get("retrieval_seen") is not False:
                failures.append(f"{sid}: round {round_index} leaked question/RAG")
            expected_thinking_budget = requested_thinking_budget(
                bool(record.get("thinking_enabled")), COMPACT_THINKING_BUDGET
            )
            if record.get("thinking_budget_tokens") != expected_thinking_budget:
                failures.append(f"{sid}: round {round_index} thinking budget provenance")
            if int(record.get("prompt_tokens") or 0) > COMPACTION_INPUT_LIMIT:
                failures.append(f"{sid}: round {round_index} prompt overflow")
            requested = int(record.get("summary_max_tokens_requested") or 0)
            api_prompt = int((record.get("summary_usage") or {}).get("prompt_tokens") or 0)
            local_prompt_with_template = int(record.get("prompt_tokens") or 0) + API_TEMPLATE_TOKEN_OVERHEAD
            measured_input = max(local_prompt_with_template, api_prompt)
            if measured_input + requested + CONTEXT_SAFETY_MARGIN > CONTEXT_WINDOW:
                failures.append(f"{sid}: round {round_index} context overflow")
            if record.get("summary_finish_reason") == "length" or not record.get("summary"):
                failures.append(f"{sid}: round {round_index} invalid summary")
        compact_state = state.get("compact_state") or {}
        reuse = reuse_map.get(sid) or {}
        tail = history[cursor:]
        if compact_state.get("compacted_cursor") != cursor:
            failures.append(f"{sid}: compact cursor mismatch")
        if compact_state.get("tail_chars") != len(tail) or compact_state.get("tail_sha256") != sha256_text(tail):
            failures.append(f"{sid}: tail provenance mismatch")
        compact_summary_sha = reusable_summary_sha256(compact_state)
        reuse_summary_sha = reusable_summary_sha256(reuse)
        if not reusable_summary(compact_state) or not compact_summary_sha:
            failures.append(f"{sid}: reusable compact state missing summary")
        if reuse_summary_sha != compact_summary_sha:
            failures.append(f"{sid}: reusable compact state missing/mismatch")
        if MATERIALIZE_SUMMARY_TAIL:
            artifact = summary_tail_map.get(sid) or {}
            expected_summary = reusable_summary(compact_state)
            expected_context = build_summary_tail_context(expected_summary, tail)
            if not artifact:
                failures.append(f"{sid}: missing summary-plus-tail artifact")
            elif (
                artifact.get("method_config_sha256") != method_config_sha256()
                or artifact.get("summary") != expected_summary
                or artifact.get("tail") != tail
                or artifact.get("combined_context") != expected_context
                or artifact.get("summary_sha256") != sha256_text(expected_summary)
                or artifact.get("tail_sha256") != sha256_text(tail)
                or artifact.get("combined_context_sha256") != sha256_text(expected_context)
                or artifact.get("tail_present") is not bool(tail)
                or artifact.get("compacted_cursor") != cursor
            ):
                failures.append(f"{sid}: summary-plus-tail artifact provenance mismatch")
        if require_final:
            final = state.get("final") or {}
            if final.get("prompt_mode") != final_prompt_mode_name():
                failures.append(f"{sid}: final prompt mode")
            if not final.get("answer") or final.get("answer_finish_reason") == "length":
                failures.append(f"{sid}: invalid final answer")
            final_requested = int(final.get("answer_max_tokens_requested") or 0)
            final_api_prompt = int((final.get("answer_usage") or {}).get("prompt_tokens") or 0)
            final_local_with_template = int(final.get("prompt_tokens") or 0) + API_TEMPLATE_TOKEN_OVERHEAD
            final_input = max(final_local_with_template, final_api_prompt)
            if final_input + final_requested + CONTEXT_SAFETY_MARGIN > CONTEXT_WINDOW:
                failures.append(f"{sid}: final context overflow")
            if final.get("tail_sha256") != sha256_text(tail):
                failures.append(f"{sid}: final tail mismatch")
            if not isinstance(final.get("evaluation"), dict):
                failures.append(f"{sid}: missing evaluation")
    report = {
        "method": METHOD_NAME,
        "expected": len(expected_ids),
        "checked": checked,
        "require_final": require_final,
        "failures": failures,
        "passed": checked == len(expected_ids) and not failures,
        "validated_at": now_iso(),
    }
    write_json_atomic(output_paths(root)["validation"], report)
    return report


def cached_prompt_tokens(usage: dict[str, Any]) -> int | None:
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        for key in ("cached_tokens", "cache_hit_tokens"):
            value = numeric_usage(details, key)
            if value is not None:
                return value
    for key in ("cached_prompt_tokens", "prompt_cache_hit_tokens", "cache_hit_tokens"):
        value = numeric_usage(usage, key)
        if value is not None:
            return value
    return None


def usage_totals(usages: list[dict[str, Any]]) -> dict[str, int]:
    totals = {
        "usage_rows": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_prompt_tokens": 0,
        "cached_usage_rows": 0,
    }
    for usage in usages:
        if not usage:
            continue
        totals["usage_rows"] += 1
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = numeric_usage(usage, key)
            if value is not None:
                totals[key] += value
        cached = cached_prompt_tokens(usage)
        if cached is not None:
            totals["cached_usage_rows"] += 1
            totals["cached_prompt_tokens"] += cached
    totals["input_miss_tokens"] = max(0, totals["prompt_tokens"] - totals["cached_prompt_tokens"])
    return totals


def merge_usage_totals(*totals_list: dict[str, int]) -> dict[str, int]:
    keys = (
        "usage_rows",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_prompt_tokens",
        "cached_usage_rows",
        "input_miss_tokens",
    )
    return {key: sum(totals.get(key, 0) for totals in totals_list) for key in keys}


def estimate_usage_cost_usd(totals: dict[str, int]) -> dict[str, float] | None:
    prices = (INPUT_MISS_PRICE_PER_MILLION_USD, INPUT_HIT_PRICE_PER_MILLION_USD, OUTPUT_PRICE_PER_MILLION_USD)
    if any(price is None for price in prices):
        return None
    input_miss = totals["input_miss_tokens"] * float(INPUT_MISS_PRICE_PER_MILLION_USD) / 1_000_000
    input_hit = totals["cached_prompt_tokens"] * float(INPUT_HIT_PRICE_PER_MILLION_USD) / 1_000_000
    output = totals["completion_tokens"] * float(OUTPUT_PRICE_PER_MILLION_USD) / 1_000_000
    return {
        "input_miss": input_miss,
        "input_cache_hit": input_hit,
        "output": output,
        "total": input_miss + input_hit + output,
    }


def write_batch_report(samples: list[dict[str, Any]], root: Path, expected_ids: set[str]) -> dict[str, Any]:
    paths = output_paths(root)
    checkpoints: dict[str, dict[str, Any]] = {}
    summary_usages: list[dict[str, Any]] = []
    answer_usages: list[dict[str, Any]] = []
    compaction_completed_ids: set[str] = set()
    final_answer_completed_ids: set[str] = set()
    for sample in samples:
        sid = sample_id(sample)
        if sid not in expected_ids:
            continue
        path = checkpoint_path(root, sid)
        if not path.exists():
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        checkpoints[sid] = state
        for record in (state.get("rounds") or {}).values():
            usage = record.get("summary_usage")
            if isinstance(usage, dict):
                summary_usages.append(usage)
        compact_state = state.get("compact_state") or {}
        if len(state.get("rounds") or {}) == COMPRESSION_ROUNDS and reusable_summary(compact_state):
            compaction_completed_ids.add(sid)
        final = state.get("final") or {}
        if final:
            final_answer_completed_ids.add(sid)
            usage = final.get("answer_usage")
            if isinstance(usage, dict):
                answer_usages.append(usage)

    materialized_ids = {
        str(row.get("stable_sample_id"))
        for row in read_jsonl(paths["summary_tail"])
        if str(row.get("stable_sample_id")) in expected_ids
    }
    evaluations = {
        str(row.get("stable_sample_id")): row
        for row in read_jsonl(paths["eval"])
        if str(row.get("stable_sample_id")) in expected_ids
    }
    terminal_failures = [
        row
        for row in read_jsonl(paths["terminal"])
        if str(row.get("stable_sample_id")) in expected_ids and row.get("status") == "failed"
    ]
    workflow_completed_ids = compaction_completed_ids if MATERIALIZE_SUMMARY_TAIL else final_answer_completed_ids
    incomplete_ids = expected_ids - workflow_completed_ids
    failed_ids = {str(row.get("stable_sample_id")) for row in terminal_failures if str(row.get("stable_sample_id")) in incomplete_ids}
    scores = [float(row.get("score") or 0.0) for row in evaluations.values()]
    correct_count = sum(bool(row.get("correct")) for row in evaluations.values())
    all_final_answers_complete = len(final_answer_completed_ids) == len(expected_ids) and len(evaluations) == len(expected_ids)
    workflow_all_complete = len(workflow_completed_ids) == len(expected_ids)
    summary_totals = usage_totals(summary_usages)
    answer_totals = usage_totals(answer_usages)
    total_usage = merge_usage_totals(summary_totals, answer_totals)
    report = {
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(),
        "expected_count": len(expected_ids),
        "checkpoint_count": len(checkpoints),
        "completed_count": len(workflow_completed_ids),
        "failed_count": len(failed_ids),
        "incomplete_count": len(incomplete_ids),
        "completed_ids": sorted(workflow_completed_ids),
        "failed_ids": sorted(failed_ids),
        "incomplete_ids": sorted(incomplete_ids),
        "workflow_all_selected_complete": workflow_all_complete,
        "compaction_completed_count": len(compaction_completed_ids),
        "compaction_completed_ids": sorted(compaction_completed_ids),
        "final_answer_completed_count": len(final_answer_completed_ids),
        "final_answer_completed_ids": sorted(final_answer_completed_ids),
        "summary_tail_artifact_count": len(materialized_ids),
        "summary_tail_missing_count": len(expected_ids - materialized_ids) if MATERIALIZE_SUMMARY_TAIL else None,
        "terminal_failures": terminal_failures,
        "evaluation": {
            "answered_count": len(evaluations),
            "correct_count": correct_count,
            "mean_score": sum(scores) / len(scores) if scores else None,
            "completed_exact_accuracy": correct_count / len(evaluations) if evaluations else None,
            "all_selected_complete": all_final_answers_complete,
            "final_exact_accuracy": correct_count / len(evaluations) if all_final_answers_complete else None,
        },
        "api_usage": {
            "compaction": summary_totals,
            "answer": answer_totals,
            "total": total_usage,
        },
        "pricing_usd_per_million_tokens": {
            "input_miss": INPUT_MISS_PRICE_PER_MILLION_USD,
            "input_cache_hit": INPUT_HIT_PRICE_PER_MILLION_USD,
            "output": OUTPUT_PRICE_PER_MILLION_USD,
        },
        "estimated_api_cost_usd": estimate_usage_cost_usd(total_usage),
        "generated_at": now_iso(),
    }
    write_json_atomic(paths["batch_report"], report)
    return report


def select_samples(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(samples, 1))
    indexed.reverse()
    if args.question_id:
        wanted = set(args.question_id)
        return [
            (index, sample)
            for index, sample in indexed
            if sample_id(sample) in wanted or str(sample.get("id")) in wanted
        ]
    start = max(0, args.start_index - 1)
    selected = indexed[start:]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def start_index_help() -> str:
    if SAMPLE_ORDER == "reverse_dataset_order":
        return "1-based offset in reverse dataset traversal; 1 starts from the final dataset row."
    return "1-based offset in dataset traversal; 1 starts from the first selected dataset row."


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-path", default=DEFAULT_DATASET_PATH, required=DEFAULT_DATASET_PATH is None)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, required=DEFAULT_OUTPUT_ROOT is None)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--api-key-file", default=DEFAULT_API_KEY_FILE)
    parser.add_argument("--tokenizer-path", default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--tokenizer-label", default=DEFAULT_TOKENIZER_LABEL)
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--max-call-sec", type=int, default=7200)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record a failed sample and continue processing remaining selected samples; exit nonzero after the batch.",
    )
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--save-reasoning", action="store_true")
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help=start_index_help(),
    )
    parser.add_argument("--limit", type=int, help="Maximum samples after applying the traversal offset.")
    parser.add_argument("--question-id", action="append", default=[])


def self_test() -> None:
    sample = {
        "stable_sample_id": "self-test",
        "setting": "ki-c",
        "question_type": FIND_DUPLICATES_TOOL,
        "question": "Does the target appear in both lists?",
        "messages": [{"role": "system", "content": "skip"}, {"role": "user", "content": "hello"}],
        "answer": True,
    }
    history, ends = render_history(sample)
    assert history == "[user]\nhello" and ends == [len(history)]
    prompt = compaction_prompt(history)
    assert CODEX_COMPACT_PROMPT in prompt and prompt.endswith("Handoff summary:")
    assert "at most 12 bullets total" not in prompt
    assert "checkpointing task, not the underlying task" not in prompt
    assert sample["question"] not in prompt and "Retrieved raw" not in prompt
    answer_prompt = final_answer_prompt(sample, "S2", "TAIL")
    assert "S2" in answer_prompt and "TAIL" in answer_prompt and sample["question"] in answer_prompt
    assert evaluate_response(sample, "<answer>yes</answer>")["correct"]
    assert CONTEXT_WINDOW - COMPACTION_INPUT_LIMIT - CONTEXT_SAFETY_MARGIN >= SUMMARY_MAX_TOKENS
    config = method_config()
    assert COMPRESSION_ROUNDS >= 1 and method_config_sha256()
    assert config["compression_rounds"] == COMPRESSION_ROUNDS
    assert config["final_prompt"] == final_prompt_config_name()
    assert config["compact_prompt_version"] == COMPACT_PROMPT_VERSION
    assert config["compact_prompt_sha256"] == sha256_text(CODEX_COMPACT_PROMPT)
    selection_samples = [
        {"stable_sample_id": f"selection-{index}", "id": f"official-{index}"}
        for index in range(1, 5)
    ]
    selection_args = argparse.Namespace(question_id=[], start_index=1, limit=None)
    assert [index for index, _ in select_samples(selection_samples, selection_args)] == [4, 3, 2, 1]
    selection_args = argparse.Namespace(question_id=[], start_index=2, limit=2)
    assert [index for index, _ in select_samples(selection_samples, selection_args)] == [3, 2]
    selection_args = argparse.Namespace(
        question_id=["selection-2", "official-4"],
        start_index=1,
        limit=None,
    )
    selected = select_samples(selection_samples, selection_args)
    assert [index for index, _ in selected] == [4, 2]
    assert base_row(selected[0][1], selected[0][0], len(selection_samples))["dataset_index"] == 4
    assert SAMPLE_ORDER == "reverse_dataset_order"
    print("self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    for command in (
        "scan-longest",
        "smoke-longest",
        "run",
        "compact-only",
        "answer-only",
        "validate",
        "validate-compactions",
        "report",
    ):
        subparser = subparsers.add_parser(command)
        add_common(subparser)
        if command in {"validate", "validate-compactions"}:
            subparser.add_argument("--longest-only", action="store_true")
    args = parser.parse_args()

    if args.command == "self-test":
        self_test()
        return

    dataset_path = Path(args.dataset_path).resolve()
    root = Path(args.output_root).resolve()
    samples = load_samples(dataset_path)
    write_run_config(root, args, len(samples))

    if args.command == "report":
        expected_ids = {sample_id(sample) for _, sample in select_samples(samples, args)}
        report = write_batch_report(samples, root, expected_ids)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.command in {"validate", "validate-compactions"}:
        if args.longest_only:
            scan_path = output_paths(root)["scan_summary"]
            if not scan_path.exists():
                raise ExperimentError("--longest-only requires scan/longest.json")
            sid = str(json.loads(scan_path.read_text(encoding="utf-8"))["longest"]["stable_sample_id"])
            expected_ids = {sid}
        else:
            expected_ids = {sample_id(sample) for _, sample in select_samples(samples, args)}
        validation = validate_output(samples, root, expected_ids, require_final=args.command == "validate")
        batch_report = write_batch_report(samples, root, expected_ids)
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        print(json.dumps({"batch_report": str(output_paths(root)["batch_report"]), "completed_count": batch_report["completed_count"]}, ensure_ascii=False))
        if not validation["passed"]:
            raise SystemExit(1)
        return

    client = ApiClient(
        args.api_base,
        args.model,
        resolve_api_key(args),
        args.timeout_sec,
        args.max_call_sec,
        args.tokenizer_path,
        args.tokenizer_label,
    )

    if args.command == "scan-longest":
        print(json.dumps(scan_longest(samples, root, client), ensure_ascii=False, indent=2))
        return

    if args.command == "smoke-longest":
        scan_path = output_paths(root)["scan_summary"]
        scan = json.loads(scan_path.read_text(encoding="utf-8")) if scan_path.exists() else scan_longest(samples, root, client)
        longest_id = str(scan["longest"]["stable_sample_id"])
        selected = [(index, sample) for index, sample in enumerate(samples, 1) if sample_id(sample) == longest_id]
    else:
        selected = select_samples(samples, args)
    if not selected:
        raise ExperimentError("No samples selected")

    batch_failures: list[dict[str, Any]] = []
    for dataset_index, sample in selected:
        try:
            if args.command == "compact-only":
                process_compaction_only(sample, dataset_index, len(samples), root, client, args)
            elif args.command == "answer-only":
                process_answer_only(sample, dataset_index, len(samples), root, client, args)
            else:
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
            batch_failures.append(failure)
            if not args.continue_on_error:
                raise
            print(
                f"[continue-on-error] sid={sample_id(sample)} "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    expected_ids = {sample_id(sample) for _, sample in selected}
    report = validate_output(samples, root, expected_ids, require_final=args.command != "compact-only")
    if batch_failures:
        write_json_atomic(
            output_paths(root)["batch_failures"],
            {
                "command": args.command,
                "continue_on_error": bool(args.continue_on_error),
                "failure_count": len(batch_failures),
                "failures": batch_failures,
                "completed_at": now_iso(),
            },
        )
        report["runner_failure_count"] = len(batch_failures)
        report["runner_failures_path"] = str(output_paths(root)["batch_failures"])
        report["passed"] = False
        write_json_atomic(output_paths(root)["validation"], report)
    batch_report = write_batch_report(samples, root, expected_ids)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"batch_report": str(output_paths(root)["batch_report"]), "completed_count": batch_report["completed_count"]}, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
