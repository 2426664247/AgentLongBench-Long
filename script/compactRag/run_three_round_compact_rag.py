#!/usr/bin/env python3
"""Two no-question Codex compactions with parameterized final-only GPU RAG.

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
COMPRESSION_ROUNDS = 2
# The server enforces this through --reasoning-budget.  It is deliberately not
# part of the compact/RAG config fingerprint: this runner can reuse completed
# no-question compact checkpoints without changing their provenance.
ANSWER_THINKING_BUDGET = 10_000
RAG_TOP_K = 30
RAG_BLOCK_SIZE = 1_024
RAG_CHUNK_OVERLAP = 128
DEFAULT_EMBEDDING_MODEL_PATH = "/root/data/models/jinaai/jina-embeddings-v2-small-en"
DEFAULT_RAG_CHUNK_TOKENIZER_PATH = "/root/data/models/tokenizers/Qwen3.6-27B"
DEFAULT_EMBEDDING_DEVICE = "cuda"
DEFAULT_EMBEDDING_BATCH_SIZE = 32
METHOD_NAME = "two_no_question_codex_compact_final_rag"
JINA_MODEL_REPO = "jinaai/jina-embeddings-v2-small-en"
JINA_MODEL_REVISION = "44e7d1d6caec8c883c2d4b207588504d519788d0"
JINA_CODE_REPO = "jinaai/jina-bert-implementation"
JINA_CODE_REVISION = "f3ec4cf7de7e561007f27c9efc7148b0bd713f81"
JINA_MAX_SEQ_LENGTH = 8_192
JINA_EMBEDDING_DIMENSION = 512
JINA_MODEL_FILE_SHA256 = {
    "model.safetensors": "c9a9a7ec012d01efd780474fbb65e25917f3a2aebdff84b5f87daa00f7e90b27",
}
JINA_CODE_FILE_SHA256 = {
    "configuration_bert.py": "3866dabde9264ef5057df1d0d7eefb4dbdf79a49e5bce6c699e7889792eaf650",
    "modeling_bert.py": "db5a054f8650e3dafc9f43dbfb82b63ea4f7abe8528d8169a593c4957b4f9902",
}
QWEN_TOKENIZER_FILE_SHA256 = {
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "5186f0defcd7f232382c7f0aebcd2252d073bb921ab240e407b7ae8745d2b29b",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "config.json": "885e6830f8d6883fefd63e3608c267452da2e6ce353a3494f42a7aa3d70c8434",
}
Q8_TOKENIZER_PROBES = {
    "Hello, world!": [9419, 11, 1814, 0],
    "round 29: Breloom and Mr. Mime": [1014, 220, 17, 24, 25, 11099, 17923, 321, 4248, 13, 79587],
}


def configure_rag_parameters(top_k: int, block_size: int, chunk_overlap: int) -> None:
    """Set one immutable RAG configuration before loading any checkpoints."""
    if top_k <= 0:
        raise ExperimentError("rag_top_k must be positive")
    if block_size <= 0:
        raise ExperimentError("rag_block_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= block_size:
        raise ExperimentError("rag_chunk_overlap must satisfy 0 <= overlap < block_size")
    global RAG_TOP_K, RAG_BLOCK_SIZE, RAG_CHUNK_OVERLAP
    RAG_TOP_K = top_k
    RAG_BLOCK_SIZE = block_size
    RAG_CHUNK_OVERLAP = chunk_overlap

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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def compaction_prompt(new_history: str, previous_summary: str = "") -> str:
    """Build the original Codex compact prompt without question or retrieval evidence."""
    pieces = [CODEX_COMPACT_PROMPT, ""]
    if previous_summary:
        pieces.extend(["Existing checkpoint summary:", previous_summary, ""])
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
    def __init__(
        self,
        model_path: str,
        chunk_tokenizer_path: str,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    ):
        from sentence_transformers import SentenceTransformer  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        self.model_path = str(Path(model_path).resolve())
        self.chunk_tokenizer_path = str(Path(chunk_tokenizer_path).resolve())
        self.device = device
        self.batch_size = batch_size
        if batch_size <= 0:
            raise ExperimentError("embedding_batch_size must be positive")
        if device.startswith("cuda"):
            import torch  # type: ignore

            if not torch.cuda.is_available():
                raise ExperimentError("CUDA is required for final RAG preparation but is unavailable")
        if not Path(self.model_path).is_dir():
            raise ExperimentError(f"Jina embedding model directory does not exist: {self.model_path}")
        model_hashes: dict[str, str] = {}
        for filename, expected in JINA_MODEL_FILE_SHA256.items():
            path = Path(self.model_path) / filename
            if not path.is_file():
                raise ExperimentError(f"Missing Jina model file: {path}")
            actual = sha256_file(path)
            model_hashes[filename] = actual
            if actual != expected:
                raise ExperimentError(
                    f"Jina model hash mismatch for {filename}: expected={expected} actual={actual}"
                )
        code_hashes: dict[str, str] = {}
        for filename, expected in JINA_CODE_FILE_SHA256.items():
            path = Path(self.model_path) / filename
            if not path.is_file():
                raise ExperimentError(f"Missing pinned Jina implementation file: {path}")
            actual = sha256_file(path)
            code_hashes[filename] = actual
            if actual != expected:
                raise ExperimentError(
                    f"Jina implementation hash mismatch for {filename}: expected={expected} actual={actual}"
                )
        tokenizer_root = Path(self.chunk_tokenizer_path)
        if not tokenizer_root.is_dir():
            raise ExperimentError(f"Qwen tokenizer directory does not exist: {tokenizer_root}")

        tokenizer_hashes: dict[str, str] = {}
        for filename, expected in QWEN_TOKENIZER_FILE_SHA256.items():
            path = tokenizer_root / filename
            if not path.is_file():
                raise ExperimentError(f"Missing Qwen tokenizer file: {path}")
            actual = sha256_file(path)
            tokenizer_hashes[filename] = actual
            if actual != expected:
                raise ExperimentError(
                    f"Qwen tokenizer hash mismatch for {filename}: expected={expected} actual={actual}"
                )
        self.chunk_tokenizer = AutoTokenizer.from_pretrained(
            self.chunk_tokenizer_path,
            trust_remote_code=True,
            local_files_only=True,
            use_fast=True,
        )
        if type(self.chunk_tokenizer).__name__ != "Qwen2TokenizerFast":
            raise ExperimentError(
                f"Expected Qwen2TokenizerFast, got {type(self.chunk_tokenizer).__name__}"
            )
        for text, expected_ids in Q8_TOKENIZER_PROBES.items():
            actual_ids = self.chunk_tokenizer.encode(text, add_special_tokens=False)
            if actual_ids != expected_ids:
                raise ExperimentError(
                    f"Qwen tokenizer does not match verified Q8_0 /tokenize probe for {text!r}: "
                    f"expected={expected_ids} actual={actual_ids}"
                )

        self.model = SentenceTransformer(
            self.model_path,
            device=device,
            trust_remote_code=True,
            local_files_only=True,
        )
        first_module = self.model._first_module()
        auto_model = getattr(first_module, "auto_model", None)
        model_class = type(auto_model).__name__
        config = getattr(auto_model, "config", None)
        config_class = type(config).__name__
        if model_class != "JinaBertModel" or config_class != "JinaBertConfig":
            raise ExperimentError(
                "Jina remote code was not loaded correctly; refusing a BertModel fallback: "
                f"model={model_class} config={config_class}"
            )
        limits = {
            "sentence_transformer": int(self.model.max_seq_length),
            "tokenizer": int(self.model.tokenizer.model_max_length),
            "config": int(getattr(config, "max_position_embeddings", 0)),
        }
        if any(value != JINA_MAX_SEQ_LENGTH for value in limits.values()):
            raise ExperimentError(f"Jina sequence length is not uniformly 8192: {limits}")
        dimension = int(self.model.get_embedding_dimension() or 0)
        if dimension != JINA_EMBEDDING_DIMENSION:
            raise ExperimentError(
                f"Jina embedding dimension mismatch: expected={JINA_EMBEDDING_DIMENSION} actual={dimension}"
            )
        self.config = {
            "retriever": "embedding",
            "embedding_model_repo": JINA_MODEL_REPO,
            "embedding_model_revision": JINA_MODEL_REVISION,
            "embedding_code_repo": JINA_CODE_REPO,
            "embedding_code_revision": JINA_CODE_REVISION,
            "embedding_code_file_sha256": code_hashes,
            "embedding_model_path": self.model_path,
            "embedding_model_file_sha256": model_hashes,
            "embedding_model_class": model_class,
            "embedding_config_class": config_class,
            "embedding_max_seq_length": JINA_MAX_SEQ_LENGTH,
            "embedding_dimension": dimension,
            "embedding_device": self.device,
            "embedding_batch_size": self.batch_size,
            "chunk_tokenizer_path": self.chunk_tokenizer_path,
            "chunk_tokenizer_class": type(self.chunk_tokenizer).__name__,
            "chunk_tokenizer_file_sha256": tokenizer_hashes,
            "q8_0_tokenizer_probe_match": True,
            "rag_top_k": RAG_TOP_K,
            "rag_block_size": RAG_BLOCK_SIZE,
            "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
            "retrieval_selection_order": "score_desc_chunk_index_tiebreak",
            "retrieval_prompt_order": "chunk_index_ascending_after_top_k",
        }
        self.config_sha256 = sha256_text(canonical_json(self.config))

    def chunks(self, text: str, block_size: int, overlap: int) -> tuple[list[dict[str, Any]], str]:
        token_ids = self.chunk_tokenizer.encode(text, add_special_tokens=False, verbose=False)
        step = max(1, block_size - overlap)
        blocks: list[dict[str, Any]] = []
        for index, start in enumerate(range(0, len(token_ids), step)):
            end = min(len(token_ids), start + block_size)
            chunk = self.chunk_tokenizer.decode(
                token_ids[start:end],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            if chunk.strip():
                blocks.append(
                    {
                        "block_id": f"mflat_c{index:05d}",
                        "chunk_index": index,
                        "chunk_start": start,
                        "chunk_end": end,
                        "chunk_unit": "qwen_tokens",
                        "chunk_tokens": end - start,
                        "chunk_tokenizer": f"qwen:{type(self.chunk_tokenizer).__name__}",
                        "chunk_tokenizer_path": self.chunk_tokenizer_path,
                        "chunk_token_ids_sha256": sha256_text(canonical_json(token_ids[start:end])),
                        "tokens_estimate": end - start,
                        "text": chunk,
                        "text_sha256": sha256_text(chunk),
                    }
                )
            if end >= len(token_ids):
                break
        return blocks, f"qwen:{type(self.chunk_tokenizer).__name__}"

    def retrieve(self, history_prefix: str, question: str, top_k: int, block_size: int, overlap: int) -> dict[str, Any]:
        import numpy as np  # type: ignore

        started = time.perf_counter()
        blocks, tokenizer = self.chunks(history_prefix, block_size, overlap)
        if len(blocks) < top_k:
            raise ExperimentError(f"Strict T{top_k} requested but prefix only has {len(blocks)} blocks")
        encoded = self.model.tokenizer(
            [block["text"] for block in blocks] + [question],
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        input_lengths = [len(ids) for ids in encoded["input_ids"]]
        block_lengths = input_lengths[:-1]
        query_length = input_lengths[-1]
        offenders = [
            f"{block['block_id']}={length}"
            for block, length in zip(blocks, block_lengths)
            if length > JINA_MAX_SEQ_LENGTH
        ]
        if query_length > JINA_MAX_SEQ_LENGTH:
            offenders.append(f"query={query_length}")
        if offenders:
            raise ExperimentError(
                "Jina embedding input would be truncated; retrieval aborted before encode: "
                + ", ".join(offenders[:12])
            )
        for block, length in zip(blocks, block_lengths):
            block["embedding_tokens"] = length
            block["embedding_max_seq_length"] = JINA_MAX_SEQ_LENGTH
            block["embedding_truncated"] = False
        embeddings = self.model.encode(
            [block["text"] for block in blocks],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=self.batch_size,
        )
        query = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=self.batch_size,
        )[0]
        if embeddings.shape != (len(blocks), JINA_EMBEDDING_DIMENSION) or query.shape != (
            JINA_EMBEDDING_DIMENSION,
        ):
            raise ExperimentError(
                f"Unexpected Jina embedding shapes: blocks={embeddings.shape} query={query.shape}"
            )
        if not np.isfinite(embeddings).all() or not np.isfinite(query).all():
            raise ExperimentError("Jina produced non-finite embeddings")
        block_norms = np.linalg.norm(embeddings, axis=1)
        query_norm = float(np.linalg.norm(query))
        if not np.allclose(block_norms, 1.0, atol=1e-4) or abs(query_norm - 1.0) > 1e-4:
            raise ExperimentError("Jina embeddings are not L2-normalized")
        scores = embeddings @ query
        if not np.isfinite(scores).all():
            raise ExperimentError("Jina produced non-finite retrieval scores")
        ranked = sorted(range(len(blocks)), key=lambda index: (-float(scores[index]), index))[:top_k]
        selected_by_relevance: list[dict[str, Any]] = []
        for rank, index in enumerate(ranked, 1):
            selected_by_relevance.append(
                {
                    "rank": rank,
                    "score": float(scores[index]),
                    "retriever": "embedding",
                    "embedding_model_path": self.model_path,
                    **blocks[index],
                }
            )
        selected = sorted(selected_by_relevance, key=lambda block: int(block["chunk_index"]))
        return {
            "retriever": "embedding",
            "rag_config_sha256": self.config_sha256,
            "embedding_model_path": self.model_path,
            "embedding_model_repo": JINA_MODEL_REPO,
            "embedding_model_revision": JINA_MODEL_REVISION,
            "embedding_code_repo": JINA_CODE_REPO,
            "embedding_code_revision": JINA_CODE_REVISION,
            "embedding_model_class": "JinaBertModel",
            "embedding_config_class": "JinaBertConfig",
            "embedding_device": self.device,
            "embedding_batch_size": self.batch_size,
            "embedding_dimension": JINA_EMBEDDING_DIMENSION,
            "embedding_max_seq_length": JINA_MAX_SEQ_LENGTH,
            "embedding_input_tokens_max": max(input_lengths),
            "embedding_query_tokens": query_length,
            "embedding_truncated_count": 0,
            "embedding_vectors_finite": True,
            "embedding_norm_min": float(block_norms.min()),
            "embedding_norm_max": float(block_norms.max()),
            "embedding_query_norm": query_norm,
            "top_k": top_k,
            "block_size": block_size,
            "chunk_overlap": overlap,
            "chunk_tokenizer": tokenizer,
            "chunk_tokenizer_path": self.chunk_tokenizer_path,
            "chunk_tokenizer_file_sha256": self.config["chunk_tokenizer_file_sha256"],
            "q8_0_tokenizer_probe_match": True,
            "retrieval_selection_order": "score_desc_chunk_index_tiebreak",
            "retrieval_prompt_order": "chunk_index_ascending_after_top_k",
            "total_blocks": len(blocks),
            "qwen_history_tokens": max(int(block["chunk_end"]) for block in blocks),
            "qwen_chunk_tokens_max": max(int(block["chunk_tokens"]) for block in blocks),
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


def final_answer_prompt(
    sample: dict[str, Any],
    summary: str,
    uncompressed_tail: str,
    rag_blocks: list[dict[str, Any]],
) -> str:
    _, history_label = knowledge_history_labels(sample)
    question = str(sample.get("question") or "")
    return (
        f"{build_system_prompt(question_type(sample), history_label)}\n\n"
        "Full-history compact summary:\n"
        f"{summary}\n\n"
        "Uncompressed recent history since the last checkpoint:\n"
        f"{uncompressed_tail}\n\n"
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
        "manifest": root / "manifests" / "two_compact_final_rag.manifest.jsonl",
        "final_retrieval_dir": root / "retrieval" / "final",
        "scan": root / "scan" / "full_prompt_tokens.jsonl",
        "scan_summary": root / "scan" / "longest.json",
        "rag_smoke": root / "summary" / "rag_smoke.json",
        "final_prompt_preflight": root / "summary" / "final_prompt_preflight.json",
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
            "method": METHOD_NAME,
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
            "embedding_device": getattr(args, "embedding_device", None)
            or existing.get("embedding_device"),
            "embedding_batch_size": getattr(args, "embedding_batch_size", None)
            or existing.get("embedding_batch_size"),
            "rag_chunk_tokenizer_path": getattr(args, "rag_chunk_tokenizer_path", None)
            or existing.get("rag_chunk_tokenizer_path"),
            "rag_stage": "prepared_before_compaction_and_used_only_for_final_answer",
            "compact_prompt_question": False,
            "compact_prompt_retrieval": False,
            "rag_retrieval_prompt_order": "chunk_index_ascending_after_top_k",
            "enable_thinking": not args.disable_thinking,
            "final_answer_thinking_budget_tokens": (
                ANSWER_THINKING_BUDGET if not args.disable_thinking else 0
            ),
            "final_answer_thinking_budget_enforced_by": "llama-server:--reasoning-budget",
            "started_at": existing.get("started_at") or now_iso(),
            "updated_at": now_iso(),
        },
    )


def record_rag_config(root: Path, retriever: RagRetriever) -> None:
    path = output_paths(root)["run_config"]
    config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    config["rag_config"] = retriever.config
    config["rag_config_sha256"] = retriever.config_sha256
    config["updated_at"] = now_iso()
    write_json_atomic(path, config)


def method_config_sha256() -> str:
    return sha256_text(
        canonical_json(
            {
                "method": METHOD_NAME,
                "compression_rounds": COMPRESSION_ROUNDS,
                "compact_prompt_question": False,
                "compact_prompt_retrieval": False,
                "final_prompt": "summary2_plus_uncompressed_tail_plus_final_retrieval_plus_question",
                "rag_top_k": RAG_TOP_K,
                "rag_block_size": RAG_BLOCK_SIZE,
                "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
            }
        )
    )


def final_retrieval_path(root: Path, sid: str) -> Path:
    return output_paths(root)["final_retrieval_dir"] / f"{sid}.json"


def record_sha256(record: dict[str, Any]) -> str:
    return sha256_text(canonical_json({key: value for key, value in record.items() if key != "record_sha256"}))


def final_retrieval_errors(
    retrieval: dict[str, Any],
    sample: dict[str, Any],
    history: str,
    rag_config_sha256: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if retrieval.get("method") != METHOD_NAME:
        errors.append("method")
    if retrieval.get("history_sha256") != sha256_text(history):
        errors.append("history_sha256")
    if retrieval.get("history_chars") != len(history):
        errors.append("history_chars")
    if retrieval.get("question_sha256") != sha256_text(str(sample.get("question") or "")):
        errors.append("question_sha256")
    if rag_config_sha256 and retrieval.get("rag_config_sha256") != rag_config_sha256:
        errors.append("rag_config_sha256")
    if not str(retrieval.get("embedding_device") or "").startswith("cuda"):
        errors.append("embedding_device")
    if retrieval.get("used_only_for_final_answer") is not True:
        errors.append("final_only")
    if retrieval.get("top_k") != RAG_TOP_K:
        errors.append("top_k")
    blocks = list(retrieval.get("retrieved_blocks") or [])
    if len(blocks) != RAG_TOP_K:
        errors.append("block_count")
        return errors
    if retrieval.get("chunk_tokenizer") != "qwen:Qwen2TokenizerFast":
        errors.append("qwen_tokenizer")
    if retrieval.get("embedding_model_class") != "JinaBertModel":
        errors.append("jina_model")
    if retrieval.get("embedding_config_class") != "JinaBertConfig":
        errors.append("jina_config")
    if int(retrieval.get("embedding_max_seq_length") or 0) != JINA_MAX_SEQ_LENGTH:
        errors.append("jina_context")
    if int(retrieval.get("embedding_truncated_count", -1)) != 0:
        errors.append("embedding_truncation")
    if not retrieval.get("q8_0_tokenizer_probe_match"):
        errors.append("q8_tokenizer_probe")
    if int(retrieval.get("qwen_chunk_tokens_max") or 0) > RAG_BLOCK_SIZE:
        errors.append("qwen_chunk_limit")
    if int(retrieval.get("embedding_input_tokens_max") or 0) > JINA_MAX_SEQ_LENGTH:
        errors.append("jina_chunk_limit")
    indices = [int(block.get("chunk_index") or -1) for block in blocks]
    ranks = {int(block.get("rank") or 0) for block in blocks}
    block_ids = [str(block.get("block_id") or "") for block in blocks]
    if indices != sorted(indices) or len(set(indices)) != RAG_TOP_K:
        errors.append("chronological_blocks")
    if ranks != set(range(1, RAG_TOP_K + 1)):
        errors.append("relevance_ranks")
    if len(set(block_ids)) != RAG_TOP_K or any(not block_id for block_id in block_ids):
        errors.append("unique_blocks")
    history_tokens = int(retrieval.get("qwen_history_tokens") or 0)
    if any(
        not str(block.get("text") or "")
        or block.get("text_sha256") != sha256_text(str(block.get("text") or ""))
        or not str(block.get("chunk_token_ids_sha256") or "")
        or block.get("chunk_unit") != "qwen_tokens"
        or int(block.get("chunk_start", -1)) < 0
        or int(block.get("chunk_end", -1)) <= int(block.get("chunk_start", -1))
        or int(block.get("chunk_end", -1)) > history_tokens
        or int(block.get("chunk_tokens") or 0)
        != int(block.get("chunk_end", -1)) - int(block.get("chunk_start", -1))
        or int(block.get("chunk_tokens") or 0) > RAG_BLOCK_SIZE
        or int(block.get("embedding_tokens") or 0) > JINA_MAX_SEQ_LENGTH
        or bool(block.get("embedding_truncated"))
        for block in blocks
    ):
        errors.append("block_provenance")
    if retrieval.get("record_sha256") != record_sha256(retrieval):
        errors.append("record_sha256")
    return errors


def load_final_retrieval(
    root: Path,
    sample: dict[str, Any],
    history: str,
    rag_config_sha256: str | None = None,
) -> dict[str, Any]:
    path = final_retrieval_path(root, sample_id(sample))
    if not path.exists():
        raise ExperimentError(
            f"Missing final RAG checkpoint: {path}. Run prepare-final-rag before starting Qwen."
        )
    retrieval = json.loads(path.read_text(encoding="utf-8"))
    errors = final_retrieval_errors(retrieval, sample, history, rag_config_sha256)
    if errors:
        raise ExperimentError(f"Invalid final RAG checkpoint {path}: {', '.join(errors)}")
    return retrieval


def prepare_final_rag(
    samples: list[dict[str, Any]],
    root: Path,
    retriever: RagRetriever,
    args: argparse.Namespace,
) -> dict[str, int]:
    prepared = 0
    skipped = 0
    for index, sample in enumerate(samples, 1):
        sid = sample_id(sample)
        history, _ = render_history(sample)
        path = final_retrieval_path(root, sid)
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not final_retrieval_errors(existing, sample, history, retriever.config_sha256):
                skipped += 1
                print(f"[final-rag] {index}/{len(samples)} sid={sid} SKIP", flush=True)
                continue
        print(f"[final-rag] {index}/{len(samples)} sid={sid} chars={len(history)}", flush=True)
        retrieval = retriever.retrieve(
            history,
            str(sample.get("question") or ""),
            RAG_TOP_K,
            RAG_BLOCK_SIZE,
            RAG_CHUNK_OVERLAP,
        )
        record = {
            **base_row(sample, index, len(samples)),
            **retrieval,
            "method": METHOD_NAME,
            "used_only_for_final_answer": True,
            "history_chars": len(history),
            "history_sha256": sha256_text(history),
            "question_sha256": sha256_text(str(sample.get("question") or "")),
            "prepared_at": now_iso(),
        }
        record["record_sha256"] = record_sha256(record)
        errors = final_retrieval_errors(record, sample, history, retriever.config_sha256)
        if errors:
            raise ExperimentError(f"Prepared final RAG failed validation for {sid}: {', '.join(errors)}")
        write_json_atomic(path, record)
        append_jsonl(
            output_paths(root)["events"],
            {**base_row(sample, index, len(samples)), "status": "final_rag_prepared", "time": now_iso()},
        )
        prepared += 1
    return {"prepared": prepared, "skipped": skipped, "total": len(samples)}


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


def load_checkpoint(
    root: Path,
    sample: dict[str, Any],
    history: str,
) -> dict[str, Any]:
    path = checkpoint_path(root, sample_id(sample))
    expected_sha = sha256_text(history)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("history_sha256") != expected_sha:
            raise ExperimentError(f"Checkpoint history hash mismatch: {path}")
        if state.get("method") != METHOD_NAME or state.get("method_config_sha256") != method_config_sha256():
            raise ExperimentError(
                "Checkpoint belongs to the previous rolling-RAG workflow; use a fresh output root: "
                f"{path}"
            )
        if state.get("question_sha256") != sha256_text(str(sample.get("question") or "")):
            raise ExperimentError(f"Checkpoint question hash mismatch: {path}")
        return state
    return {
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(),
        "stable_sample_id": sample_id(sample),
        "history_sha256": expected_sha,
        "history_chars": len(history),
        "question_sha256": sha256_text(str(sample.get("question") or "")),
        "rounds": {},
        "final": None,
        "created_at": now_iso(),
    }


def save_checkpoint(root: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = now_iso()
    write_json_atomic(checkpoint_path(root, str(state["stable_sample_id"])), state)


def prepared_final_prompt(
    sample: dict[str, Any],
    root: Path,
    final_retrieval: dict[str, Any],
) -> tuple[dict[str, Any], str, str, int, str]:
    """Reconstruct the answer prompt without issuing a compact or answer request."""
    sid = sample_id(sample)
    history, _ = render_history(sample)
    state = load_checkpoint(root, sample, history)
    cursor = 0
    summary = ""
    for round_index in range(1, COMPRESSION_ROUNDS + 1):
        record = (state.get("rounds") or {}).get(str(round_index)) or {}
        if int(record.get("cursor_before", -1)) != cursor:
            raise ExperimentError(f"Round {round_index} cursor chain mismatch for {sid}")
        if record.get("prompt_mode") != "codex_compact_no_question":
            raise ExperimentError(f"Round {round_index} was not a no-question Codex compact for {sid}")
        if record.get("question_seen") is not False or record.get("retrieval_seen") is not False:
            raise ExperimentError(f"Round {round_index} compact leaked question or retrieval for {sid}")
        cursor = int(record.get("cursor_after", -1))
        if cursor < 0 or cursor > len(history):
            raise ExperimentError(f"Round {round_index} cursor out of range for {sid}")
        summary = str(record.get("summary") or "")
        if not summary:
            raise ExperimentError(f"Round {round_index} checkpoint has empty summary for {sid}")
    tail = history[cursor:]
    prompt = final_answer_prompt(sample, summary, tail, list(final_retrieval["retrieved_blocks"]))
    return state, summary, tail, cursor, prompt


def preflight_final_prompts(
    samples: list[dict[str, Any]],
    root: Path,
    client: ApiClient,
    rag_config_sha256: str,
) -> dict[str, Any]:
    """Tokenize every final prompt and persist only hashes/counts, never prompt text."""
    records: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for index, sample in enumerate(samples, 1):
        sid = sample_id(sample)
        try:
            history, _ = render_history(sample)
            retrieval = load_final_retrieval(root, sample, history, rag_config_sha256)
            _, summary, tail, cursor, prompt = prepared_final_prompt(sample, root, retrieval)
            prompt_tokens, prompt_tokenizer = client.tokenize(prompt)
            summary_tokens, _ = client.tokenize(summary)
            tail_tokens, _ = client.tokenize(tail)
            retrieval_tokens, _ = client.tokenize(format_rag_blocks(list(retrieval["retrieved_blocks"])))
            question_tokens, _ = client.tokenize(str(sample.get("question") or ""))
            safe = prompt_tokens + ANSWER_MAX_TOKENS + CONTEXT_SAFETY_MARGIN <= CONTEXT_WINDOW
            records[sid] = {
                "passed": safe,
                "prompt_sha256": sha256_text(prompt),
                "prompt_tokens": prompt_tokens,
                "prompt_tokenizer": prompt_tokenizer,
                "answer_max_tokens_requested": ANSWER_MAX_TOKENS,
                "context_safety_margin": CONTEXT_SAFETY_MARGIN,
                "context_window": CONTEXT_WINDOW,
                "summary_tokens": summary_tokens,
                "tail_tokens": tail_tokens,
                "retrieval_tokens": retrieval_tokens,
                "retrieved_tokens_estimate": retrieval.get("retrieved_tokens_estimate"),
                "question_tokens": question_tokens,
                "tail_cursor_start": cursor,
                "rag_record_sha256": retrieval.get("record_sha256"),
            }
            if not safe:
                failures.append(
                    f"{sid}: prompt={prompt_tokens} + answer={ANSWER_MAX_TOKENS} + "
                    f"margin={CONTEXT_SAFETY_MARGIN} exceeds context={CONTEXT_WINDOW}"
                )
            print(
                f"[preflight] {index}/{len(samples)} sid={sid} prompt_tokens={prompt_tokens} "
                f"safe={safe}",
                flush=True,
            )
        except Exception as exc:
            records[sid] = {"passed": False, "error_type": type(exc).__name__, "error": str(exc)[:2000]}
            failures.append(f"{sid}: {type(exc).__name__}: {exc}")
            print(f"[preflight-failed] {index}/{len(samples)} sid={sid} {type(exc).__name__}: {exc}", flush=True)
    report = {
        "method": METHOD_NAME,
        "method_config_sha256": method_config_sha256(),
        "rag_config_sha256": rag_config_sha256,
        "rag_top_k": RAG_TOP_K,
        "rag_block_size": RAG_BLOCK_SIZE,
        "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
        "expected": len(samples),
        "checked": len(records),
        "records": records,
        "failures": failures,
        "passed": len(records) == len(samples) and not failures,
        "preflighted_at": now_iso(),
    }
    write_json_atomic(output_paths(root)["final_prompt_preflight"], report)
    if not report["passed"]:
        raise ExperimentError(f"Final prompt preflight failed for {len(failures)} sample(s)")
    return report


def load_preflight_records(
    root: Path,
    rag_config_sha256: str,
    selected: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    path = output_paths(root)["final_prompt_preflight"]
    if not path.exists():
        raise ExperimentError("Missing final prompt preflight; run preflight-final-prompts before answering")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("method") != METHOD_NAME or report.get("method_config_sha256") != method_config_sha256():
        raise ExperimentError("Final prompt preflight belongs to a different method configuration")
    if report.get("rag_config_sha256") != rag_config_sha256:
        raise ExperimentError("Final prompt preflight belongs to a different RAG configuration")
    if not report.get("passed"):
        raise ExperimentError("Final prompt preflight did not pass; answers are blocked")
    records = report.get("records") or {}
    missing = [sample_id(sample) for sample in selected if not (records.get(sample_id(sample)) or {}).get("passed")]
    if missing:
        raise ExperimentError(f"Final prompt preflight is missing/failed for {len(missing)} selected sample(s): {missing[:3]}")
    return {sample_id(sample): dict(records[sample_id(sample)]) for sample in selected}


def process_sample(
    sample: dict[str, Any],
    index: int,
    total: int,
    root: Path,
    client: ApiClient,
    final_retrieval: dict[str, Any],
    preflight_record: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    paths = output_paths(root)
    sid = sample_id(sample)
    history, message_ends = render_history(sample)
    state = load_checkpoint(root, sample, history)
    cursor = 0
    previous_summary = ""
    base = base_row(sample, index, total)
    append_jsonl(paths["events"], {**base, "status": "sample_started", "time": now_iso()})

    for round_index in range(1, COMPRESSION_ROUNDS + 1):
        key = str(round_index)
        record = state["rounds"].get(key)
        if record:
            if int(record.get("cursor_before", -1)) != cursor:
                raise ExperimentError(f"Round {round_index} cursor chain mismatch for {sid}")
            if record.get("prompt_mode") != "codex_compact_no_question":
                raise ExperimentError(f"Round {round_index} was not a no-question Codex compact for {sid}")
            if record.get("question_seen") is not False or record.get("retrieval_seen") is not False:
                raise ExperimentError(f"Round {round_index} compact leaked question or retrieval for {sid}")
            cursor = int(record["cursor_after"])
            previous_summary = str(record.get("summary") or "")
            if not previous_summary:
                raise ExperimentError(f"Round {round_index} checkpoint has empty summary")
            print(f"[resume] sid={sid} round={round_index} cursor={cursor}", flush=True)
            continue
        else:
            prompt_builder = lambda segment, ps=previous_summary: compaction_prompt(segment, ps)
            carry_tokens = client.tokenize(prompt_builder(""))[0]
            if carry_tokens > CARRY_TOKEN_LIMIT:
                raise ExperimentError(f"carry_overflow round={round_index} tokens={carry_tokens} limit={CARRY_TOKEN_LIMIT}")
            cursor_before = cursor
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
                "prompt_mode": "codex_compact_no_question",
                "question_seen": False,
                "retrieval_seen": False,
                "completed_at": now_iso(),
            }
            state["rounds"][key] = record
            cursor = cursor_after
            save_checkpoint(root, state)
            summary_row = {**base, **{k: v for k, v in record.items() if k not in {"summary", "reasoning"}}, "compact_summary": previous_summary}
            round_path = root / "rounds" / f"round{round_index}.summaries.jsonl"
            append_once(round_path, (sid, round_index), summary_row, ("stable_sample_id", "round_index"))
            append_jsonl(paths["events"], {**base, "round_index": round_index, "status": "summarized", "time": now_iso()})

    if cursor > len(history):
        raise ExperimentError(f"Compaction cursor exceeds history cursor={cursor} total_chars={len(history)}")
    tail = history[cursor:]
    retrieval_sha = str(final_retrieval["record_sha256"])
    state["final_retrieval"] = {
        "relative_path": str(final_retrieval_path(root, sid).relative_to(root)),
        "record_sha256": retrieval_sha,
        "rag_config_sha256": final_retrieval["rag_config_sha256"],
        "used_only_for_final_answer": True,
    }

    if not state.get("final"):
        prompt = final_answer_prompt(sample, previous_summary, tail, list(final_retrieval["retrieved_blocks"]))
        prompt_tokens, prompt_tokenizer = client.tokenize(prompt)
        if preflight_record.get("prompt_sha256") != sha256_text(prompt):
            raise ExperimentError(f"Final prompt differs from the approved preflight for {sid}")
        if int(preflight_record.get("prompt_tokens") or -1) != prompt_tokens:
            raise ExperimentError(f"Final prompt token count differs from the approved preflight for {sid}")
        request_max = min(ANSWER_MAX_TOKENS, CONTEXT_WINDOW - prompt_tokens - CONTEXT_SAFETY_MARGIN)
        if request_max != ANSWER_MAX_TOKENS:
            raise ExperimentError(f"Final answer output budget reduced to {request_max}")
        print(f"[answer] sid={sid} prompt_tokens={prompt_tokens}", flush=True)
        result = call_with_retries(client, prompt, request_max, not args.disable_thinking, args.attempts)
        evaluation = evaluate_response(sample, str(result["content"]))
        state["final"] = {
            "prompt_mode": "compact_summary2_plus_tail_plus_final_retrieval_plus_question",
            "thinking_enabled": not args.disable_thinking,
            "thinking_budget_tokens": (
                ANSWER_THINKING_BUDGET if not args.disable_thinking else 0
            ),
            "thinking_budget_enforced_by": "llama-server:--reasoning-budget",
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
            "tail_cursor_start": cursor,
            "tail_chars": len(tail),
            "tail_sha256": sha256_text(tail),
            "retrieval_record_sha256": retrieval_sha,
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
            "compact_round_count": len(state["rounds"]),
            "compacted_cursor": cursor,
            "uncompressed_tail_chars": len(tail),
            "final_retrieval_record_sha256": retrieval_sha,
            "completed_at": now_iso(),
        },
        ("stable_sample_id",),
    )
    append_jsonl(paths["terminal"], {**base, "status": "completed", "time": now_iso()})
    return state


def _validate_legacy_rolling_output(samples: list[dict[str, Any]], root: Path, expected_ids: set[str] | None = None) -> dict[str, Any]:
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
        state_rag_config = str(state.get("rag_config_sha256") or "")
        if not state_rag_config:
            failures.append(f"{sid}: missing Jina/Qwen RAG configuration fingerprint")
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
            if retrieval.get("rag_config_sha256") != state_rag_config:
                failures.append(f"{sid}: round {round_index} RAG configuration fingerprint mismatch")
            if retrieval.get("top_k") != RAG_TOP_K or len(retrieval.get("retrieved_blocks") or []) != RAG_TOP_K:
                failures.append(f"{sid}: round {round_index} not strict T{RAG_TOP_K}")
            if retrieval.get("chunk_tokenizer") != "qwen:Qwen2TokenizerFast":
                failures.append(f"{sid}: round {round_index} did not use the Qwen tokenizer")
            if retrieval.get("embedding_model_class") != "JinaBertModel":
                failures.append(f"{sid}: round {round_index} did not use JinaBertModel")
            if int(retrieval.get("embedding_max_seq_length") or 0) != JINA_MAX_SEQ_LENGTH:
                failures.append(f"{sid}: round {round_index} Jina max sequence length mismatch")
            if int(retrieval.get("embedding_truncated_count", -1)) != 0:
                failures.append(f"{sid}: round {round_index} embedding truncation detected")
            if not retrieval.get("q8_0_tokenizer_probe_match"):
                failures.append(f"{sid}: round {round_index} Q8_0 tokenizer probe mismatch")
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
            indices = [int(block.get("chunk_index") or 0) for block in blocks]
            if indices != sorted(indices) or len(set(indices)) != RAG_TOP_K:
                failures.append(f"{sid}: round {round_index} RAG blocks are not chronological")
            ranks = {int(block.get("rank") or 0) for block in blocks}
            if ranks != set(range(1, RAG_TOP_K + 1)):
                failures.append(f"{sid}: round {round_index} relevance ranks are incomplete")
            if any(
                int(block.get("chunk_tokens") or 0) <= 0
                or int(block.get("chunk_tokens") or 0) > RAG_BLOCK_SIZE
                or int(block.get("embedding_tokens") or 0) > JINA_MAX_SEQ_LENGTH
                or bool(block.get("embedding_truncated"))
                for block in blocks
            ):
                failures.append(f"{sid}: round {round_index} invalid Qwen/Jina block metadata")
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


def validate_output(samples: list[dict[str, Any]], root: Path, expected_ids: set[str] | None = None) -> dict[str, Any]:
    ids = expected_ids or {sample_id(sample) for sample in samples}
    failures: list[str] = []
    checked = 0
    run_config = (
        json.loads(output_paths(root)["run_config"].read_text(encoding="utf-8"))
        if output_paths(root)["run_config"].exists()
        else {}
    )
    rag_config_sha256 = str(run_config.get("rag_config_sha256") or "")
    if not rag_config_sha256:
        failures.append("run_config: missing final Jina RAG configuration fingerprint")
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
        if state.get("method") != METHOD_NAME or state.get("method_config_sha256") != method_config_sha256():
            failures.append(f"{sid}: method/checkpoint configuration mismatch")
            continue
        if state.get("history_sha256") != sha256_text(history):
            failures.append(f"{sid}: history hash mismatch")
        if state.get("question_sha256") != sha256_text(str(sample.get("question") or "")):
            failures.append(f"{sid}: question hash mismatch")
        if len(state.get("rounds") or {}) != COMPRESSION_ROUNDS:
            failures.append(f"{sid}: compact round count != {COMPRESSION_ROUNDS}")
            continue
        cursor = 0
        for round_index in range(1, COMPRESSION_ROUNDS + 1):
            record = state["rounds"].get(str(round_index)) or {}
            if int(record.get("cursor_before", -1)) != cursor:
                failures.append(f"{sid}: round {round_index} cursor chain")
            cursor = int(record.get("cursor_after") or 0)
            if cursor > len(history):
                failures.append(f"{sid}: round {round_index} cursor exceeds history")
            if record.get("prompt_mode") != "codex_compact_no_question":
                failures.append(f"{sid}: round {round_index} is not no-question Codex compact")
            if record.get("question_seen") is not False or record.get("retrieval_seen") is not False:
                failures.append(f"{sid}: round {round_index} leaked question/RAG")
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

        try:
            retrieval = load_final_retrieval(root, sample, history, rag_config_sha256 or None)
        except ExperimentError as exc:
            failures.append(f"{sid}: {exc}")
            retrieval = None
        final_retrieval = state.get("final_retrieval") or {}
        if retrieval is not None:
            if final_retrieval.get("record_sha256") != retrieval.get("record_sha256"):
                failures.append(f"{sid}: final retrieval checkpoint mismatch")
            if final_retrieval.get("used_only_for_final_answer") is not True:
                failures.append(f"{sid}: final retrieval marked as compact input")

        final = state.get("final") or {}
        tail = history[cursor:]
        if final.get("tail_cursor_start") != cursor:
            failures.append(f"{sid}: final tail cursor mismatch")
        if final.get("tail_chars") != len(tail) or final.get("tail_sha256") != sha256_text(tail):
            failures.append(f"{sid}: final tail provenance mismatch")
        if retrieval is not None and final.get("retrieval_record_sha256") != retrieval.get("record_sha256"):
            failures.append(f"{sid}: final answer retrieval hash mismatch")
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
        "method": METHOD_NAME,
        "expected": len(ids),
        "checked": checked,
        "failures": failures,
        "passed": checked == len(ids) and not failures,
        "validated_at": now_iso(),
    }
    write_json_atomic(output_paths(root)["validation"], report)
    return report


def run_rag_smoke(
    samples: list[dict[str, Any]],
    root: Path,
    retriever: RagRetriever,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if args.question_id:
        selected = select_samples(samples, args)
        if not selected:
            raise ExperimentError(f"rag-smoke question id did not match any sample: {args.question_id}")
    else:
        selected = [max(samples, key=lambda sample: len(render_history(sample)[0]))]
    if len(selected) != 1:
        raise ExperimentError(f"rag-smoke requires exactly one sample, selected={len(selected)}")
    sample = selected[0]
    history, _ = render_history(sample)
    retrieval = retriever.retrieve(
        history,
        str(sample.get("question") or ""),
        RAG_TOP_K,
        RAG_BLOCK_SIZE,
        RAG_CHUNK_OVERLAP,
    )
    blocks = list(retrieval.get("retrieved_blocks") or [])
    indices = [int(block.get("chunk_index") or 0) for block in blocks]
    ranks = {int(block.get("rank") or 0) for block in blocks}
    history_tokens = int(retrieval.get("qwen_history_tokens") or 0)
    checks = {
        "jina_model_class": retrieval.get("embedding_model_class") == "JinaBertModel",
        "jina_config_class": retrieval.get("embedding_config_class") == "JinaBertConfig",
        "jina_max_seq_length_8192": retrieval.get("embedding_max_seq_length") == JINA_MAX_SEQ_LENGTH,
        "embedding_dimension_512": retrieval.get("embedding_dimension") == JINA_EMBEDDING_DIMENSION,
        "embedding_vectors_finite": retrieval.get("embedding_vectors_finite") is True,
        "embedding_vectors_normalized": (
            abs(float(retrieval.get("embedding_norm_min") or 0.0) - 1.0) <= 1e-4
            and abs(float(retrieval.get("embedding_norm_max") or 0.0) - 1.0) <= 1e-4
            and abs(float(retrieval.get("embedding_query_norm") or 0.0) - 1.0) <= 1e-4
        ),
        "embedding_no_truncation": (
            retrieval.get("embedding_truncated_count") == 0
            and int(retrieval.get("embedding_input_tokens_max") or 0) <= JINA_MAX_SEQ_LENGTH
        ),
        "embedding_device_cuda": str(retrieval.get("embedding_device") or "").startswith("cuda"),
        "qwen_tokenizer_class": retrieval.get("chunk_tokenizer") == "qwen:Qwen2TokenizerFast",
        "q8_0_tokenizer_probe_match": retrieval.get("q8_0_tokenizer_probe_match") is True,
        "qwen_chunk_limit": int(retrieval.get("qwen_chunk_tokens_max") or 0) <= RAG_BLOCK_SIZE,
        "strict_top_k": len(blocks) == RAG_TOP_K,
        "unique_blocks": len({str(block.get("block_id")) for block in blocks}) == RAG_TOP_K,
        "complete_relevance_ranks": ranks == set(range(1, RAG_TOP_K + 1)),
        "chronological_prompt_order": indices == sorted(indices) and len(set(indices)) == RAG_TOP_K,
        "history_token_interval_provenance": all(
            str(block.get("text") or "")
            and block.get("chunk_unit") == "qwen_tokens"
            and int(block.get("chunk_start", -1)) >= 0
            and int(block.get("chunk_end", -1)) > int(block.get("chunk_start", -1))
            and int(block.get("chunk_end", -1)) <= history_tokens
            and int(block.get("chunk_tokens") or 0)
            == int(block.get("chunk_end", -1)) - int(block.get("chunk_start", -1))
            and bool(block.get("chunk_token_ids_sha256"))
            for block in blocks
        ),
        "rag_config_fingerprint": retrieval.get("rag_config_sha256") == retriever.config_sha256,
    }
    report = {
        **base_row(sample, 1, 1),
        "history_chars": len(history),
        "history_sha256": sha256_text(history),
        "question_sha256": sha256_text(str(sample.get("question") or "")),
        "rag_config": retriever.config,
        "rag_config_sha256": retriever.config_sha256,
        "checks": checks,
        "passed": all(checks.values()),
        "retrieval": retrieval,
        "completed_at": now_iso(),
    }
    write_json_atomic(output_paths(root)["rag_smoke"], report)
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise ExperimentError(f"rag-smoke failed checks: {failed}")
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
    parser.add_argument("--rag-top-k", type=int, default=RAG_TOP_K)
    parser.add_argument("--rag-block-size", type=int, default=RAG_BLOCK_SIZE)
    parser.add_argument("--rag-chunk-overlap", type=int, default=RAG_CHUNK_OVERLAP)
    if embedding:
        parser.add_argument("--embedding-model-path", default=DEFAULT_EMBEDDING_MODEL_PATH)
        parser.add_argument("--rag-chunk-tokenizer-path", default=DEFAULT_RAG_CHUNK_TOKENIZER_PATH)
        parser.add_argument("--embedding-device", default=DEFAULT_EMBEDDING_DEVICE)
        parser.add_argument("--embedding-batch-size", type=int, default=DEFAULT_EMBEDDING_BATCH_SIZE)


def self_test() -> None:
    configure_rag_parameters(960, 32, 8)
    assert RAG_TOP_K == 960 and RAG_BLOCK_SIZE == 32 and RAG_CHUNK_OVERLAP == 8
    assert '"rag_top_k":960' in canonical_json(
        {
            "rag_top_k": RAG_TOP_K,
            "rag_block_size": RAG_BLOCK_SIZE,
            "rag_chunk_overlap": RAG_CHUNK_OVERLAP,
        }
    )
    sample = {
        "stable_sample_id": "self-test",
        "setting": "ki-c",
        "question_type": FIND_DUPLICATES_TOOL,
        "messages": [{"role": "system", "content": "skip"}, {"role": "user", "content": "hello"}],
        "answer": True,
        "question": "Does it contain the target?",
    }
    history, ends = render_history(sample)
    assert history == "[user]\nhello" and ends == [len(history)]
    prompt = compaction_prompt(history)
    assert CODEX_COMPACT_PROMPT in prompt and prompt.endswith("Handoff summary:")
    assert "Question:" not in prompt and "Retrieved raw" not in prompt
    final_prompt = final_answer_prompt(
        sample,
        "S2",
        "uncompressed-tail",
        [{"rank": 1, "block_id": "block-1", "score": 1.0, "text": "evidence"}],
    )
    assert "S2" in final_prompt and "uncompressed-tail" in final_prompt and sample["question"] in final_prompt
    assert evaluate_response(sample, "<answer>yes</answer>")["correct"]
    assert len(parse_list("<answer>A and B</answer>")) == 2
    assert CONTEXT_WINDOW - COMPACTION_INPUT_LIMIT - CONTEXT_SAFETY_MARGIN >= SUMMARY_MAX_TOKENS
    assert COMPRESSION_ROUNDS == 2
    assert method_config_sha256()
    relevance_order = [
        {"rank": 1, "chunk_index": 9},
        {"rank": 2, "chunk_index": 2},
        {"rank": 3, "chunk_index": 5},
    ]
    chronological = sorted(relevance_order, key=lambda block: block["chunk_index"])
    assert [block["chunk_index"] for block in chronological] == [2, 5, 9]
    assert {block["rank"] for block in chronological} == {1, 2, 3}
    print("self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    scan_parser = subparsers.add_parser("scan-longest")
    add_common(scan_parser)
    smoke_parser = subparsers.add_parser("smoke-longest")
    add_common(smoke_parser)
    prepare_parser = subparsers.add_parser("prepare-final-rag")
    add_common(prepare_parser, embedding=True)
    rag_smoke_parser = subparsers.add_parser("rag-smoke")
    add_common(rag_smoke_parser, embedding=True)
    preflight_parser = subparsers.add_parser("preflight-final-prompts")
    add_common(preflight_parser)
    run_parser = subparsers.add_parser("run")
    add_common(run_parser)
    run_parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record a terminal row for a failed sample and continue with the remaining samples.",
    )
    validate_parser = subparsers.add_parser("validate")
    add_common(validate_parser)
    validate_parser.add_argument("--longest-only", action="store_true")
    args = parser.parse_args()

    if args.command == "self-test":
        self_test()
        return

    configure_rag_parameters(args.rag_top_k, args.rag_block_size, args.rag_chunk_overlap)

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

    if args.command in {"rag-smoke", "prepare-final-rag"}:
        retriever = RagRetriever(
            args.embedding_model_path,
            args.rag_chunk_tokenizer_path,
            args.embedding_device,
            args.embedding_batch_size,
        )
        record_rag_config(root, retriever)
        if args.command == "prepare-final-rag":
            selected = select_samples(samples, args)
            if not selected:
                raise ExperimentError("No samples selected for final RAG preparation")
            report = prepare_final_rag(selected, root, retriever, args)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
        report = run_rag_smoke(samples, root, retriever, args)
        retrieval = report["retrieval"]
        print(
            json.dumps(
                {
                    "passed": report["passed"],
                    "stable_sample_id": report["stable_sample_id"],
                    "history_chars": report["history_chars"],
                    "total_blocks": retrieval["total_blocks"],
                    "qwen_chunk_tokens_max": retrieval["qwen_chunk_tokens_max"],
                    "embedding_input_tokens_max": retrieval["embedding_input_tokens_max"],
                    "retrieved_chunk_indices": [
                        block["chunk_index"] for block in retrieval["retrieved_blocks"]
                    ],
                    "retrieval_time_sec": retrieval["retrieval_time_sec"],
                    "checks": report["checks"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "preflight-final-prompts":
        selected = select_samples(samples, args)
        if not selected:
            raise ExperimentError("No samples selected for final prompt preflight")
        run_config = json.loads(output_paths(root)["run_config"].read_text(encoding="utf-8"))
        rag_config_sha256 = str(run_config.get("rag_config_sha256") or "")
        if not rag_config_sha256:
            raise ExperimentError("Missing prepared Jina RAG configuration; run prepare-final-rag first")
        report = preflight_final_prompts(selected, root, make_client(args), rag_config_sha256)
        print(json.dumps(report, ensure_ascii=False, indent=2))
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

    run_config = json.loads(output_paths(root)["run_config"].read_text(encoding="utf-8"))
    rag_config_sha256 = str(run_config.get("rag_config_sha256") or "")
    if not rag_config_sha256:
        raise ExperimentError("Missing prepared Jina RAG configuration; run prepare-final-rag before starting Qwen")
    preflight_records = load_preflight_records(root, rag_config_sha256, selected)
    for position, sample in enumerate(selected, 1):
        try:
            history, _ = render_history(sample)
            final_retrieval = load_final_retrieval(root, sample, history, rag_config_sha256)
            process_sample(
                sample,
                position,
                len(selected),
                root,
                client,
                final_retrieval,
                preflight_records[sample_id(sample)],
                args,
            )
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
            if not getattr(args, "continue_on_error", False):
                raise
            print(
                f"[failed] {position}/{len(selected)} sid={sample_id(sample)} "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    report = validate_output(samples, root, {sample_id(sample) for sample in selected})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
