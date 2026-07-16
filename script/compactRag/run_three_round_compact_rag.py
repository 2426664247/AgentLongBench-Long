#!/usr/bin/env python3
"""Three-round Codex checkpoint compaction with rolling T30 RAG.

The runner is intentionally self-contained so the validated server copy can be
committed without importing the historical FourDatasetsMotivation project.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterable
import urllib.request


DEFAULT_API_BASE = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "qwen3.6-27b-fp8"
CONTEXT_WINDOW = 262_144
COMPACTION_INPUT_LIMIT = 232_000
SUMMARY_MAX_TOKENS = 25_000
ANSWER_MAX_TOKENS = 20_000
CONTEXT_SAFETY_MARGIN = 1_024
CARRY_TOKEN_LIMIT = 70_000
COMPRESSION_ROUNDS = 3
RAG_TOP_K = 30
RAG_BLOCK_SIZE = 1_024
RAG_CHUNK_OVERLAP = 128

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


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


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
        handle.write(json_line(row) + "\n")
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


def load_samples(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ExperimentError(f"No samples found in {path}")
    ids = [sample_id(row) for row in rows]
    if len(ids) != len(set(ids)):
        raise ExperimentError("Dataset stable_sample_id values are not unique")
    return rows


def sample_id(sample: dict[str, Any]) -> str:
    sid = sample.get("stable_sample_id")
    if sid:
        return str(sid)
    return sha256_text("|".join(str(sample.get(k, "")) for k in ("id", "sample_id", "question_type")))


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
    text_parts: list[str] = []
    message_ends: list[int] = []
    cursor = 0
    for index, item in enumerate(rendered):
        if index:
            text_parts.append("\n\n")
            cursor += 2
        text_parts.append(item)
        cursor += len(item)
        message_ends.append(cursor)
    return "".join(text_parts), message_ends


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


def format_rag_blocks(blocks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[Retrieved block rank={block.get('rank')} block_id={block.get('block_id')} score={block.get('score')}]\n"
        f"{block.get('text', '')}"
        for block in blocks
    )


def compaction_prompt(new_history: str, previous_summary: str = "", rag_blocks: list[dict[str, Any]] | None = None) -> str:
    pieces = [CODEX_COMPACT_PROMPT, ""]
    if previous_summary:
        pieces.extend(["Existing checkpoint summary:", previous_summary, ""])
    if rag_blocks:
        pieces.extend(["Retrieved raw evidence from already processed history:", format_rag_blocks(rag_blocks), ""])
    pieces.extend(
        [
            "New conversation history since the checkpoint:" if previous_summary else "Conversation history to compact:",
            new_history,
            "",
            "Handoff summary:",
        ]
    )
    return "\n".join(pieces)


class ApiClient:
    def __init__(self, api_base: str, model: str, api_key: str, timeout: int, max_sample_sec: int):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_sample_sec = max_sample_sec
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, url: str, payload: dict[str, Any], timeout: int | None = None):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        return self.opener.open(request, timeout=timeout or self.timeout)

    def tokenize(self, text: str) -> tuple[int, str]:
        url = self.api_base.removesuffix("/v1") + "/tokenize"
        with self._request(url, {"content": text, "add_special": False}, timeout=max(self.timeout, 600)) as response:
            obj = json.loads(response.read().decode("utf-8"))
        if "tokens" in obj:
            return len(obj["tokens"]), "llama.cpp:/tokenize"
        if "count" in obj:
            return int(obj["count"]), "llama.cpp:/tokenize"
        raise ExperimentError(f"Unexpected /tokenize response keys: {list(obj)}")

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
        start = time.perf_counter()
        content: list[str] = []
        reasoning: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        first_token: float | None = None
        with self._request(url, payload, timeout=self.timeout) as response:
            for raw_line in response:
                elapsed = time.perf_counter() - start
                if elapsed > self.max_sample_sec:
                    raise TimeoutError(f"Sample exceeded max_sample_sec={self.max_sample_sec}")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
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
                if visible:
                    content.append(str(visible))
                if thought:
                    reasoning.append(str(thought))
        visible_text = re.sub(r"(?is)<think>.*?</think>|</?think>", "", "".join(content)).strip()
        return {
            "content": visible_text,
            "raw_content": "".join(content),
            "reasoning": "".join(reasoning),
            "finish_reason": finish_reason,
            "usage": usage,
            "timing": {
                "ttft_sec": first_token,
                "total_sec": time.perf_counter() - start,
                "reasoning_chars": sum(len(x) for x in reasoning),
                "content_chars": sum(len(x) for x in content),
            },
        }


def call_with_retries(
    client: ApiClient,
    prompt: str,
    max_tokens: int,
    enable_thinking: bool,
    attempts: int,
) -> dict[str, Any]:
    error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            result = client.chat(prompt, max_tokens, enable_thinking)
            if result.get("finish_reason") == "length":
                raise ExperimentError(f"finish_reason=length at max_tokens={max_tokens}")
            if not str(result.get("content") or "").strip():
                raise ExperimentError("Model returned an empty visible response")
            return result
        except ExperimentError:
            raise
        except Exception as exc:
            error = exc
            print(f"[retry] attempt={attempt}/{attempts} {type(exc).__name__}: {exc}", flush=True)
            if attempt < attempts:
                time.sleep(min(30, 5 * attempt))
    raise ExperimentError(f"All {attempts} API attempts failed: {error}")


def find_segment_end(
    history: str,
    message_ends: list[int],
    start: int,
    build_prompt: Callable[[str], str],
    client: ApiClient,
    limit: int,
) -> tuple[int, int]:
    full_prompt = build_prompt(history[start:])
    full_tokens, _ = client.tokenize(full_prompt)
    if full_tokens <= limit:
        return len(history), full_tokens

    boundaries = [value for value in message_ends if value > start]
    lo, hi = 0, len(boundaries)
    best_end = start
    best_tokens = client.tokenize(build_prompt(""))[0]
    while lo < hi:
        mid = (lo + hi) // 2
        end = boundaries[mid]
        tokens = client.tokenize(build_prompt(history[start:end]))[0]
        if tokens <= limit:
            best_end, best_tokens = end, tokens
            lo = mid + 1
        else:
            hi = mid

    next_candidates = [value for value in boundaries if value > best_end]
    upper = next_candidates[0] if next_candidates else len(history)
    char_lo, char_hi = best_end, upper
    while char_lo + 1 < char_hi:
        mid = (char_lo + char_hi) // 2
        tokens = client.tokenize(build_prompt(history[start:mid]))[0]
        if tokens <= limit:
            best_end, best_tokens = mid, tokens
            char_lo = mid
        else:
            char_hi = mid
    if best_end <= start:
        raise ExperimentError(f"No history text fits below compaction limit={limit}")
    return best_end, best_tokens


class RagRetriever:
    def __init__(self, model_path: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_path = model_path
        self.device = device
        self.model = SentenceTransformer(model_path, device=device)

    @staticmethod
    def chunks(text: str, block_size: int, overlap: int) -> tuple[list[dict[str, Any]], str]:
        import tiktoken  # type: ignore

        encoder = tiktoken.get_encoding("cl100k_base")
        token_ids = encoder.encode(text)
        step = max(1, block_size - overlap)
        blocks: list[dict[str, Any]] = []
        for index, start in enumerate(range(0, len(token_ids), step)):
            end = min(len(token_ids), start + block_size)
            chunk = encoder.decode(token_ids[start:end])
            if chunk.strip():
                blocks.append(
                    {
                        "block_id": f"mflat_c{index:05d}",
                        "chunk_index": index,
                        "chunk_start": start,
                        "chunk_end": end,
                        "tokens_estimate": end - start,
                        "text": chunk,
                        "text_sha256": sha256_text(chunk),
                    }
                )
            if end >= len(token_ids):
                break
        return blocks, "tiktoken:cl100k_base"

    def retrieve(self, history_prefix: str, question: str, top_k: int, block_size: int, overlap: int) -> dict[str, Any]:
        started = time.perf_counter()
        blocks, tokenizer = self.chunks(history_prefix, block_size, overlap)
        if len(blocks) < top_k:
            raise ExperimentError(f"Strict T{top_k} requested but prefix only has {len(blocks)} blocks")
        embeddings = self.model.encode(
            [block["text"] for block in blocks],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=64,
        )
        query = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scores = embeddings @ query
        ranked = sorted(range(len(blocks)), key=lambda index: (-float(scores[index]), index))[:top_k]
        selected: list[dict[str, Any]] = []
        for rank, index in enumerate(ranked, 1):
            selected.append(
                {
                    "rank": rank,
                    "score": float(scores[index]),
                    "retriever": "embedding",
                    "embedding_model_path": self.model_path,
                    **blocks[index],
                }
            )
        return {
            "retriever": "embedding",
            "embedding_model_path": self.model_path,
            "embedding_device": self.device,
            "top_k": top_k,
            "block_size": block_size,
            "chunk_overlap": overlap,
            "chunk_tokenizer": tokenizer,
            "total_blocks": len(blocks),
            "retrieved_tokens_estimate": sum(int(block["tokens_estimate"]) for block in selected),
            "retrieved_blocks": selected,
            "retrieval_time_sec": time.perf_counter() - started,
        }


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


def final_answer_prompt(sample: dict[str, Any], summary: str, rag_blocks: list[dict[str, Any]]) -> str:
    _, history_label = knowledge_history_labels(sample)
    question = str(sample.get("question") or "")
    return (
        f"{build_system_prompt(question_type(sample), history_label)}\n\n"
        "Full-history compact summary:\n"
        f"{summary}\n\n"
        "Retrieved raw history blocks:\n"
        f"{format_rag_blocks(rag_blocks)}\n\n"
        f"Question:\n{question}\n\n"
        "Do not explain, do not repeat retrieved blocks, and do not list candidate lists.\n\n"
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
    if qtype in {COUNT_FREQUENCY_TOOL, COUNT_CORRECTNESS_ENV, COUNT_FREQUENCY_ENV, FIND_ROUND_LARGEST_VALUE_ENV, WEIGHTED_SUMMATION_ENV}:
        prediction = parse_number(response)
        score = float(prediction is not None and prediction == to_number(reference))
    elif qtype == FIND_DUPLICATES_TOOL:
        prediction = parse_boolean(response)
        ref = reference if isinstance(reference, bool) else str(reference).lower() in {"yes", "true", "1"}
        score = float(prediction is not None and prediction == ref)
    elif qtype == FIND_TARGET_OFFSETS_TOOL:
        prediction = parse_list(response)
        ref = reference if isinstance(reference, list) else parse_list(f"<answer>{reference}</answer>")
        pred_norm, ref_norm = [normalize_name(x) for x in prediction], [normalize_name(x) for x in ref]
        score = 1.0 if len(pred_norm) >= 2 and pred_norm[:2] == ref_norm[:2] else 0.5 if pred_norm and ref_norm and pred_norm[0] == ref_norm[0] else 0.0
    elif qtype == INTERSECTION and history_label == "Verbose-Response":
        metric = "f1"
        prediction = parse_list(response)
        ref = reference if isinstance(reference, list) else [x for x in re.split(r"[,\s]+", str(reference or "")) if x]
        pred_set, ref_set = set(prediction), set(str(x) for x in ref)
        if not pred_set and not ref_set:
            score = 1.0
        elif pred_set and ref_set:
            overlap = len(pred_set & ref_set)
            precision, recall = overlap / len(pred_set), overlap / len(ref_set)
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
        "answers": root / "answers" / "final.answers.jsonl",
        "eval": root / "eval" / "final.eval.jsonl",
        "manifest": root / "manifests" / "three_round.manifest.jsonl",
        "scan": root / "scan" / "full_prompt_tokens.jsonl",
        "scan_summary": root / "scan" / "longest.json",
        "validation": root / "summary" / "validation_report.json",
        "run_config": root / "summary" / "run_config.json",
    }


def append_once(path: Path, key: tuple[Any, ...], row: dict[str, Any], fields: tuple[str, ...]) -> None:
    for existing in read_jsonl(path):
        if tuple(existing.get(field) for field in fields) == key:
            return
    append_jsonl(path, row)


def base_row(sample: dict[str, Any], index: int, total: int) -> dict[str, Any]:
    return {
        "stable_sample_id": sample_id(sample),
        "dataset_index": sample.get("dataset_index", index),
        "index": index,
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


def write_run_config(root: Path, args: argparse.Namespace, sample_count: int) -> None:
    paths = output_paths(root)
    existing: dict[str, Any] = {}
    if paths["run_config"].exists():
        existing = json.loads(paths["run_config"].read_text(encoding="utf-8"))
    write_json_atomic(
        paths["run_config"],
        {
            **existing,
            "method": "three_round_codex_compact_rag_t30",
            "last_command": args.command,
            "model": args.model,
            "api_base": args.api_base,
            "dataset_path": str(Path(args.dataset_path).resolve()),
            "sample_count": sample_count,
            "context_window": CONTEXT_WINDOW,
            "compaction_input_limit": COMPACTION_INPUT_LIMIT,
            "summary_max_tokens": SUMMARY_MAX_TOKENS,
            "answer_max_tokens": ANSWER_MAX_TOKENS,
            "context_safety_margin": CONTEXT_SAFETY_MARGIN,
            "compression_rounds": COMPRESSION_ROUNDS,
            "carry_token_limit": CARRY_TOKEN_LIMIT,
            "rag_top_k": RAG_TOP_K,
            "rag_block_size": RAG_BLOCK_SIZE,
            "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
            "embedding_model_path": getattr(args, "embedding_model_path", None)
            or existing.get("embedding_model_path"),
            "enable_thinking": not args.disable_thinking,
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
    longest = max(existing.values(), key=lambda row: (int(row["full_codex_prompt_tokens"]), int(row.get("dataset_index") or 0)))
    summary = {"dataset_rows": len(samples), "longest": longest, "completed_at": now_iso()}
    write_json_atomic(paths["scan_summary"], summary)
    return summary


def checkpoint_path(root: Path, sid: str) -> Path:
    return root / "checkpoints" / f"{sid}.json"


def load_checkpoint(root: Path, sample: dict[str, Any], history: str) -> dict[str, Any]:
    path = checkpoint_path(root, sample_id(sample))
    expected_sha = sha256_text(history)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("history_sha256") != expected_sha:
            raise ExperimentError(f"Checkpoint history hash mismatch: {path}")
        return state
    return {
        "stable_sample_id": sample_id(sample),
        "history_sha256": expected_sha,
        "history_chars": len(history),
        "rounds": {},
        "final": None,
        "created_at": now_iso(),
    }


def save_checkpoint(root: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = now_iso()
    write_json_atomic(checkpoint_path(root, str(state["stable_sample_id"])), state)


def process_sample(
    sample: dict[str, Any],
    index: int,
    total: int,
    root: Path,
    client: ApiClient,
    retriever: RagRetriever,
    args: argparse.Namespace,
) -> dict[str, Any]:
    paths = output_paths(root)
    sid = sample_id(sample)
    history, message_ends = render_history(sample)
    state = load_checkpoint(root, sample, history)
    cursor = 0
    previous_summary = ""
    previous_rag: list[dict[str, Any]] = []
    base = base_row(sample, index, total)
    append_jsonl(paths["events"], {**base, "status": "sample_started", "time": now_iso()})

    for round_index in range(1, COMPRESSION_ROUNDS + 1):
        key = str(round_index)
        record = state["rounds"].get(key)
        if record:
            if int(record.get("cursor_before", -1)) != cursor:
                raise ExperimentError(f"Round {round_index} cursor chain mismatch for {sid}")
            cursor = int(record["cursor_after"])
            previous_summary = str(record.get("summary") or "")
            if not previous_summary:
                raise ExperimentError(f"Round {round_index} checkpoint has empty summary")
            if record.get("retrieval"):
                previous_rag = list(record["retrieval"]["retrieved_blocks"])
                print(f"[resume] sid={sid} round={round_index} cursor={cursor}", flush=True)
                continue
        else:
            prompt_builder = lambda segment, ps=previous_summary, pr=previous_rag: compaction_prompt(segment, ps, pr)
            carry_tokens = client.tokenize(prompt_builder(""))[0]
            if carry_tokens > CARRY_TOKEN_LIMIT:
                raise ExperimentError(f"carry_overflow round={round_index} tokens={carry_tokens} limit={CARRY_TOKEN_LIMIT}")
            cursor_before = cursor
            if round_index == COMPRESSION_ROUNDS:
                cursor_after = len(history)
                prompt = prompt_builder(history[cursor:cursor_after])
                prompt_tokens, prompt_tokenizer = client.tokenize(prompt)
                if prompt_tokens > COMPACTION_INPUT_LIMIT:
                    raise ExperimentError(
                        f"three_round_overflow prompt_tokens={prompt_tokens} limit={COMPACTION_INPUT_LIMIT} remaining_chars={len(history)-cursor}"
                    )
            else:
                cursor_after, prompt_tokens = find_segment_end(
                    history, message_ends, cursor, prompt_builder, client, COMPACTION_INPUT_LIMIT
                )
                prompt = prompt_builder(history[cursor:cursor_after])
                prompt_tokenizer = "llama.cpp:/tokenize"
            request_max = min(
                SUMMARY_MAX_TOKENS,
                CONTEXT_WINDOW - prompt_tokens - CONTEXT_SAFETY_MARGIN,
            )
            if request_max != SUMMARY_MAX_TOKENS:
                raise ExperimentError(
                    f"Summary output budget reduced unexpectedly: request={request_max} configured={SUMMARY_MAX_TOKENS}"
                )
            print(
                f"[summary] sid={sid} round={round_index} carry={carry_tokens} prompt={prompt_tokens} "
                f"chars={cursor_before}:{cursor_after}",
                flush=True,
            )
            result = call_with_retries(
                client, prompt, request_max, not args.disable_thinking, args.attempts
            )
            previous_summary = str(result["content"])
            summary_tokens, summary_tokenizer = client.tokenize(previous_summary)
            record = {
                "round_index": round_index,
                "cursor_before": cursor_before,
                "cursor_after": cursor_after,
                "cursor_before_location": cursor_location(cursor_before, message_ends, len(history)),
                "cursor_after_location": cursor_location(cursor_after, message_ends, len(history)),
                "new_history_chars": cursor_after - cursor_before,
                "new_history_sha256": sha256_text(history[cursor_before:cursor_after]),
                "carry_tokens": carry_tokens,
                "prompt_tokens": prompt_tokens,
                "prompt_tokenizer": prompt_tokenizer,
                "prompt_sha256": sha256_text(prompt),
                "summary": previous_summary,
                "summary_sha256": sha256_text(previous_summary),
                "summary_tokens": summary_tokens,
                "summary_tokenizer": summary_tokenizer,
                "summary_max_tokens_requested": request_max,
                "summary_finish_reason": result.get("finish_reason"),
                "summary_usage": result.get("usage"),
                "summary_timing": result.get("timing"),
                "reasoning": result.get("reasoning") if args.save_reasoning else None,
                "retrieval": None,
                "completed_at": None,
            }
            state["rounds"][key] = record
            cursor = cursor_after
            save_checkpoint(root, state)
            summary_row = {**base, **{k: v for k, v in record.items() if k not in {"summary", "reasoning", "retrieval"}}, "compact_summary": previous_summary}
            round_path = root / "rounds" / f"round{round_index}.summaries.jsonl"
            append_once(round_path, (sid, round_index), summary_row, ("stable_sample_id", "round_index"))
            append_jsonl(paths["events"], {**base, "round_index": round_index, "status": "summarized", "time": now_iso()})

        if not record.get("retrieval"):
            print(f"[rag] sid={sid} round={round_index} prefix_chars={cursor}", flush=True)
            retrieval = retriever.retrieve(
                history[:cursor],
                str(sample.get("question") or ""),
                RAG_TOP_K,
                RAG_BLOCK_SIZE,
                RAG_CHUNK_OVERLAP,
            )
            if int(retrieval["top_k"]) != RAG_TOP_K or len(retrieval["retrieved_blocks"]) != RAG_TOP_K:
                raise ExperimentError(f"Round {round_index} did not produce strict T{RAG_TOP_K}")
            retrieval.update(
                {
                    "round_index": round_index,
                    "prefix_chars": cursor,
                    "prefix_sha256": sha256_text(history[:cursor]),
                    "retrieved_at": now_iso(),
                }
            )
            record["retrieval"] = retrieval
            record["completed_at"] = now_iso()
            state["rounds"][key] = record
            save_checkpoint(root, state)
            retrieval_row = {**base, **{k: v for k, v in retrieval.items()}}
            retrieval_path = root / "retrieval" / f"round{round_index}.retrieval.jsonl"
            append_once(retrieval_path, (sid, round_index), retrieval_row, ("stable_sample_id", "round_index"))
            append_jsonl(paths["events"], {**base, "round_index": round_index, "status": "retrieved", "time": now_iso()})
        previous_rag = list(record["retrieval"]["retrieved_blocks"])

    if cursor != len(history):
        raise ExperimentError(f"three_round_overflow cursor={cursor} total_chars={len(history)}")

    if not state.get("final"):
        prompt = final_answer_prompt(sample, previous_summary, previous_rag)
        prompt_tokens, prompt_tokenizer = client.tokenize(prompt)
        request_max = min(ANSWER_MAX_TOKENS, CONTEXT_WINDOW - prompt_tokens - CONTEXT_SAFETY_MARGIN)
        if request_max != ANSWER_MAX_TOKENS:
            raise ExperimentError(f"Final answer output budget reduced to {request_max}")
        print(f"[answer] sid={sid} prompt_tokens={prompt_tokens}", flush=True)
        result = call_with_retries(client, prompt, request_max, not args.disable_thinking, args.attempts)
        evaluation = evaluate_response(sample, str(result["content"]))
        state["final"] = {
            "prompt_tokens": prompt_tokens,
            "prompt_tokenizer": prompt_tokenizer,
            "prompt_sha256": sha256_text(prompt),
            "answer": result["content"],
            "answer_sha256": sha256_text(str(result["content"])),
            "answer_max_tokens_requested": request_max,
            "answer_finish_reason": result.get("finish_reason"),
            "answer_usage": result.get("usage"),
            "answer_timing": result.get("timing"),
            "reasoning": result.get("reasoning") if args.save_reasoning else None,
            "evaluation": evaluation,
            "answered_at": now_iso(),
        }
        save_checkpoint(root, state)
        answer_row = {**base, **{k: v for k, v in state["final"].items() if k not in {"evaluation", "reasoning"}}}
        append_once(paths["answers"], (sid,), answer_row, ("stable_sample_id",))
        append_once(paths["eval"], (sid,), {**base, **evaluation}, ("stable_sample_id",))
    append_once(
        paths["manifest"],
        (sid,),
        {
            **base,
            "history_chars": len(history),
            "history_sha256": sha256_text(history),
            "round_count": len(state["rounds"]),
            "final_cursor": cursor,
            "completed_at": now_iso(),
        },
        ("stable_sample_id",),
    )
    append_jsonl(paths["terminal"], {**base, "status": "completed", "time": now_iso()})
    return state


def validate_output(samples: list[dict[str, Any]], root: Path, expected_ids: set[str] | None = None) -> dict[str, Any]:
    ids = expected_ids or {sample_id(sample) for sample in samples}
    failures: list[str] = []
    checked = 0
    for sample in samples:
        sid = sample_id(sample)
        if sid not in ids:
            continue
        history, _ = render_history(sample)
        path = checkpoint_path(root, sid)
        if not path.exists():
            failures.append(f"{sid}: missing checkpoint")
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        checked += 1
        if len(state.get("rounds") or {}) != COMPRESSION_ROUNDS:
            failures.append(f"{sid}: round count != {COMPRESSION_ROUNDS}")
            continue
        previous = 0
        for round_index in range(1, COMPRESSION_ROUNDS + 1):
            record = state["rounds"].get(str(round_index)) or {}
            if record.get("cursor_before") != previous:
                failures.append(f"{sid}: round {round_index} cursor chain")
            previous = int(record.get("cursor_after") or 0)
            if int(record.get("prompt_tokens") or 0) > COMPACTION_INPUT_LIMIT:
                failures.append(f"{sid}: round {round_index} prompt overflow")
            requested = int(record.get("summary_max_tokens_requested") or 0)
            api_prompt_tokens = int((record.get("summary_usage") or {}).get("prompt_tokens") or 0)
            measured_input = max(int(record.get("prompt_tokens") or 0), api_prompt_tokens)
            if measured_input + requested + CONTEXT_SAFETY_MARGIN > CONTEXT_WINDOW:
                failures.append(f"{sid}: round {round_index} context safety overflow")
            if int(record.get("carry_tokens") or 0) > CARRY_TOKEN_LIMIT:
                failures.append(f"{sid}: round {round_index} carry overflow")
            if record.get("summary_finish_reason") == "length" or not record.get("summary"):
                failures.append(f"{sid}: round {round_index} invalid summary")
            retrieval = record.get("retrieval") or {}
            if retrieval.get("top_k") != RAG_TOP_K or len(retrieval.get("retrieved_blocks") or []) != RAG_TOP_K:
                failures.append(f"{sid}: round {round_index} not strict T{RAG_TOP_K}")
            if retrieval.get("prefix_chars") != record.get("cursor_after"):
                failures.append(f"{sid}: round {round_index} RAG future/prefix mismatch")
            prefix_chars = int(retrieval.get("prefix_chars") or 0)
            prefix = history[:prefix_chars]
            if retrieval.get("prefix_sha256") != sha256_text(prefix):
                failures.append(f"{sid}: round {round_index} RAG prefix hash mismatch")
            blocks = retrieval.get("retrieved_blocks") or []
            if any(not str(block.get("text") or "") or str(block.get("text")) not in prefix for block in blocks):
                failures.append(f"{sid}: round {round_index} RAG contains non-prefix text")
            block_ids = [str(block.get("block_id") or "") for block in blocks]
            if len(set(block_ids)) != RAG_TOP_K or any(not value for value in block_ids):
                failures.append(f"{sid}: round {round_index} RAG block ids are not unique")
        if previous != int(state.get("history_chars") or -1):
            failures.append(f"{sid}: final cursor is not EOF")
        final = state.get("final") or {}
        if not final.get("answer") or final.get("answer_finish_reason") == "length":
            failures.append(f"{sid}: invalid final answer")
        final_requested = int(final.get("answer_max_tokens_requested") or 0)
        final_api_prompt = int((final.get("answer_usage") or {}).get("prompt_tokens") or 0)
        final_input = max(int(final.get("prompt_tokens") or 0), final_api_prompt)
        if final_input + final_requested + CONTEXT_SAFETY_MARGIN > CONTEXT_WINDOW:
            failures.append(f"{sid}: final answer context safety overflow")
        if not isinstance(final.get("evaluation"), dict):
            failures.append(f"{sid}: missing evaluation")
    report = {
        "expected": len(ids),
        "checked": checked,
        "failures": failures,
        "passed": checked == len(ids) and not failures,
        "validated_at": now_iso(),
    }
    write_json_atomic(output_paths(root)["validation"], report)
    return report


def select_samples(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.question_id:
        wanted = set(args.question_id)
        return [sample for sample in samples if sample_id(sample) in wanted or str(sample.get("id")) in wanted]
    start = max(0, args.start_index - 1)
    selected = samples[start:]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def make_client(args: argparse.Namespace) -> ApiClient:
    return ApiClient(args.api_base, args.model, args.api_key, args.timeout_sec, args.max_sample_sec)


def add_common(parser: argparse.ArgumentParser, *, embedding: bool = False) -> None:
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--max-sample-sec", type=int, default=7200)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--save-reasoning", action="store_true")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question-id", action="append", default=[])
    if embedding:
        parser.add_argument("--embedding-model-path", required=True)


def self_test() -> None:
    sample = {
        "stable_sample_id": "self-test",
        "setting": "ki-c",
        "question_type": FIND_DUPLICATES_TOOL,
        "messages": [{"role": "system", "content": "skip"}, {"role": "user", "content": "hello"}],
        "answer": True,
    }
    history, ends = render_history(sample)
    assert history == "[user]\nhello" and ends == [len(history)]
    prompt = compaction_prompt(history)
    assert CODEX_COMPACT_PROMPT in prompt and prompt.endswith("Handoff summary:")
    assert evaluate_response(sample, "<answer>yes</answer>")["correct"]
    assert len(parse_list("<answer>A and B</answer>")) == 2
    assert CONTEXT_WINDOW - COMPACTION_INPUT_LIMIT - CONTEXT_SAFETY_MARGIN >= SUMMARY_MAX_TOKENS
    print("self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    scan_parser = subparsers.add_parser("scan-longest")
    add_common(scan_parser)
    smoke_parser = subparsers.add_parser("smoke-longest")
    add_common(smoke_parser, embedding=True)
    run_parser = subparsers.add_parser("run")
    add_common(run_parser, embedding=True)
    validate_parser = subparsers.add_parser("validate")
    add_common(validate_parser)
    validate_parser.add_argument("--longest-only", action="store_true")
    args = parser.parse_args()

    if args.command == "self-test":
        self_test()
        return

    dataset_path = Path(args.dataset_path).resolve()
    root = Path(args.output_root).resolve()
    samples = load_samples(dataset_path)
    write_run_config(root, args, len(samples))

    if args.command == "scan-longest":
        result = scan_longest(samples, root, make_client(args))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "validate":
        if args.longest_only:
            scan_summary = output_paths(root)["scan_summary"]
            if not scan_summary.exists():
                raise ExperimentError("--longest-only requires an existing scan/longest.json")
            longest_id = str(json.loads(scan_summary.read_text(encoding="utf-8"))["longest"]["stable_sample_id"])
            selected = [sample for sample in samples if sample_id(sample) == longest_id]
        else:
            selected = select_samples(samples, args)
        report = validate_output(samples, root, {sample_id(sample) for sample in selected})
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return

    client = make_client(args)
    if args.command == "smoke-longest":
        summary_path = output_paths(root)["scan_summary"]
        if summary_path.exists():
            scan = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            scan = scan_longest(samples, root, client)
        longest_id = str(scan["longest"]["stable_sample_id"])
        selected = [sample for sample in samples if sample_id(sample) == longest_id]
    else:
        selected = select_samples(samples, args)
    if not selected:
        raise ExperimentError("No samples selected")

    retriever = RagRetriever(args.embedding_model_path, "cpu")
    for position, sample in enumerate(selected, 1):
        try:
            process_sample(sample, position, len(selected), root, client, retriever, args)
        except Exception as exc:
            append_jsonl(
                output_paths(root)["terminal"],
                {
                    **base_row(sample, position, len(selected)),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:2000],
                    "time": now_iso(),
                },
            )
            raise
    report = validate_output(samples, root, {sample_id(sample) for sample in selected})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
