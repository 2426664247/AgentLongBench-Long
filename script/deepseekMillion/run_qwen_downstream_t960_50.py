#!/usr/bin/env python3
"""Jina T960 (32-token blocks, overlap 8) DeepSeek-50 Compact+RAG entrypoint."""

from __future__ import annotations

import argparse

import run_qwen_downstream_50 as downstream


METHOD_NAME = "deepseek_1m_summary_tail_qwen_prefix_rag_jina_t960_b32_o8"
OUTPUT_DIRECTORY_NAME = "deepseek_million_qwen_q8_compact_rag_jina_t960_b32_o8_50"
RAG_TOP_K = 960
RAG_BLOCK_SIZE = 32
RAG_CHUNK_OVERLAP = 8


downstream.METHOD_COMPACT_RAG = METHOD_NAME
downstream.METHOD_OUTPUT_NAMES[METHOD_NAME] = OUTPUT_DIRECTORY_NAME
downstream.RAG_TOP_K = RAG_TOP_K
downstream.RAG_BLOCK_SIZE = RAG_BLOCK_SIZE
downstream.RAG_CHUNK_OVERLAP = RAG_CHUNK_OVERLAP
downstream.rag.configure_rag_parameters(RAG_TOP_K, RAG_BLOCK_SIZE, RAG_CHUNK_OVERLAP)


_base_self_test = downstream.self_test


def self_test() -> None:
    _base_self_test()
    assert downstream.METHOD_OUTPUT_NAMES[downstream.METHOD_COMPACT_RAG] == OUTPUT_DIRECTORY_NAME
    assert downstream.RAG_TOP_K * downstream.RAG_BLOCK_SIZE == 30_720
    context = {
        "history": "history",
        "prefix": "prefix",
        "artifact": {"compacted_cursor": len("prefix")},
    }
    stale_t30 = {
        "corpus_scope": "deepseek_compacted_history_prefix",
        "history_sha256": downstream.sha256_text("history"),
        "prefix_sha256": downstream.sha256_text("prefix"),
        "compacted_cursor": len("prefix"),
        "top_k": 30,
        "block_size": 1_024,
        "chunk_overlap": 128,
        "retrieved_blocks": [],
        "embedding_device": "cuda",
    }
    failures = downstream.validate_retrieval(
        context, stale_t30, argparse.Namespace(embedding_device="cuda")
    )
    assert "strict_top_k" in failures and "chunk_config" in failures
    print("deepseek-qwen-downstream-t960 self-test: PASS")


downstream.self_test = self_test


if __name__ == "__main__":
    downstream.main()
