#!/usr/bin/env python3
"""Copy verified CompactOnly two-round states into a final-RAG output root.

The script never changes the source root and intentionally clears only the
CompactOnly final answer, so the destination can resume its two compactions
without reissuing them and add a separately fingerprinted final RAG stage.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPACT_ONLY = HERE.parent / "compactOnly"
for directory in (HERE, COMPACT_ONLY):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_three_round_compact_rag as rag  # noqa: E402
from run_two_round_compact_only import render_history, sample_id, sha256_text  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--source-compact-root", required=True)
    parser.add_argument("--destination-root", required=True)
    parser.add_argument("--rag-top-k", type=int, default=30)
    parser.add_argument("--rag-block-size", type=int, default=32)
    parser.add_argument("--rag-chunk-overlap", type=int, default=8)
    args = parser.parse_args()
    rag.configure_rag_parameters(args.rag_top_k, args.rag_block_size, args.rag_chunk_overlap)
    dataset = Path(args.dataset_path).resolve()
    source = Path(args.source_compact_root).resolve()
    destination = Path(args.destination_root).resolve()
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite existing destination: {destination}")
    samples = read_jsonl(dataset)
    copied = 0
    for sample in samples:
        sid = sample_id(sample)
        source_path = source / "checkpoints" / f"{sid}.json"
        if not source_path.exists():
            raise SystemExit(f"Missing CompactOnly checkpoint: {source_path}")
        state = json.loads(source_path.read_text(encoding="utf-8"))
        history, _ = render_history(sample)
        rounds = state.get("rounds") or {}
        if set(rounds) != {"1", "2"}:
            raise SystemExit(f"{sid}: expected exactly two compact rounds")
        if state.get("history_sha256") != sha256_text(history):
            raise SystemExit(f"{sid}: history provenance mismatch")
        if state.get("question_sha256") != sha256_text(str(sample.get("question") or "")):
            raise SystemExit(f"{sid}: question provenance mismatch")
        cursor = 0
        for index in (1, 2):
            record = rounds[str(index)]
            if record.get("summary_finish_reason") != "stop" or not str(record.get("summary") or "").strip():
                raise SystemExit(f"{sid}: round {index} is not a normal compact checkpoint")
            if int(record.get("cursor_before", -1)) != cursor:
                raise SystemExit(f"{sid}: round {index} cursor chain mismatch")
            if record.get("question_seen") is not False or record.get("retrieval_seen") is not False:
                raise SystemExit(f"{sid}: round {index} leaked question or RAG")
            cursor = int(record.get("cursor_after", -1))
        state["method"] = rag.METHOD_NAME
        state["method_config_sha256"] = rag.method_config_sha256()
        state["final"] = None
        state.pop("final_retrieval", None)
        target = destination / "checkpoints" / f"{sid}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        copied += 1
    provenance = {
        "source_compact_root": str(source),
        "dataset_path": str(dataset),
        "copied_checkpoints": copied,
        "method": rag.METHOD_NAME,
        "method_config_sha256": rag.method_config_sha256(),
        "rag_top_k": args.rag_top_k,
        "rag_block_size": args.rag_block_size,
        "rag_chunk_overlap": args.rag_chunk_overlap,
    }
    target = destination / "provenance" / "compactonly_reuse.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
