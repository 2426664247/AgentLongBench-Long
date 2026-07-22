#!/usr/bin/env python3
"""Build a self-contained, answer-only bundle from completed CompactOnly runs.

The bundle deliberately copies only verified two-round checkpoint state.  It
never invokes a model or changes the source experiment output root.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_two_round_compact_only import (  # noqa: E402
    COMPRESSION_ROUNDS,
    METHOD_NAME,
    method_config_sha256,
    render_history,
    sample_id,
    sha256_text,
)


SELECTION_SCHEMA_VERSION = 1
PURE_ANSWER_RE = re.compile(r"\s*<answer>.*?</answer>\s*", re.DOTALL)


class SelectionError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SelectionError(f"Missing required file: {path}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SelectionError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise SelectionError(f"Expected object at {path}:{line_number}")
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_by_id(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("stable_sample_id") or "")
        if not sid:
            raise SelectionError(f"{source} row has no stable_sample_id")
        if sid in result:
            raise SelectionError(f"Duplicate stable_sample_id in {source}: {sid}")
        result[sid] = row
    return result


def is_normal_summary(row: dict[str, Any], round_index: int, min_summary_tokens: int) -> list[str]:
    errors: list[str] = []
    content = str(row.get("compact_summary") or "")
    if row.get("round_index") != round_index:
        errors.append(f"round_index={row.get('round_index')!r}")
    if row.get("summary_finish_reason") != "stop":
        errors.append(f"finish_reason={row.get('summary_finish_reason')!r}")
    if int(row.get("summary_tokens") or 0) < min_summary_tokens:
        errors.append(f"summary_tokens<{min_summary_tokens}")
    if not content.strip():
        errors.append("empty_summary")
    if PURE_ANSWER_RE.fullmatch(content):
        errors.append("pure_answer_summary")
    if row.get("question_seen") is not False:
        errors.append("question_seen")
    if row.get("retrieval_seen") is not False:
        errors.append("retrieval_seen")
    return errors


def verify_checkpoint(
    state: dict[str, Any], sample: dict[str, Any], round1: dict[str, Any], round2: dict[str, Any]
) -> list[str]:
    history, _ = render_history(sample)
    sid = sample_id(sample)
    errors: list[str] = []
    if state.get("method") != METHOD_NAME:
        errors.append("method")
    if state.get("method_config_sha256") != method_config_sha256():
        errors.append("method_config_sha256")
    if state.get("stable_sample_id") != sid:
        errors.append("stable_sample_id")
    if state.get("history_sha256") != sha256_text(history):
        errors.append("history_sha256")
    if state.get("question_sha256") != sha256_text(str(sample.get("question") or "")):
        errors.append("question_sha256")
    rounds = state.get("rounds") or {}
    for index, row in ((1, round1), (2, round2)):
        record = rounds.get(str(index)) or {}
        if record.get("summary_sha256") != row.get("summary_sha256"):
            errors.append(f"round{index}_summary_sha256")
        if record.get("cursor_before") != row.get("cursor_before") or record.get("cursor_after") != row.get("cursor_after"):
            errors.append(f"round{index}_cursor")
    if int(round2.get("cursor_before") or -1) != int(round1.get("cursor_after") or -2):
        errors.append("round_cursor_continuity")
    compact = state.get("compact_state") or {}
    cursor = int(compact.get("compacted_cursor") or -1)
    tail = history[cursor:] if 0 <= cursor <= len(history) else ""
    if compact.get("round_count") != COMPRESSION_ROUNDS:
        errors.append("compact_round_count")
    if cursor != int(round2.get("cursor_after") or -2):
        errors.append("compacted_cursor")
    if compact.get("round2_summary_sha256") != round2.get("summary_sha256"):
        errors.append("round2_summary_sha256")
    if compact.get("tail_sha256") != sha256_text(tail):
        errors.append("tail_sha256")
    if compact.get("tail_chars") != len(tail):
        errors.append("tail_chars")
    return errors


def build_subset(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = Path(args.dataset_path).resolve()
    source_root = Path(args.source_output_root).resolve()
    destination = Path(args.destination_root).resolve()
    if destination.exists():
        raise SelectionError(f"Destination already exists; refuse to overwrite: {destination}")
    samples = read_jsonl(dataset_path)
    if args.count <= 0:
        raise SelectionError("--count must be positive")
    if args.min_summary_tokens <= 0:
        raise SelectionError("--min-summary-tokens must be positive")

    round1 = unique_by_id(read_jsonl(source_root / "rounds" / "round1.summaries.jsonl"), "round1 summaries")
    round2 = unique_by_id(read_jsonl(source_root / "rounds" / "round2.summaries.jsonl"), "round2 summaries")
    reuse = unique_by_id(read_jsonl(source_root / "reuse" / "compact_states.jsonl"), "reuse states")
    selected: list[tuple[int, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []

    indexed_samples = list(enumerate(samples, 1))
    if args.sample_order == "descending":
        indexed_samples.reverse()

    for dataset_index, sample in indexed_samples:
        sid = sample_id(sample)
        r1, r2 = round1.get(sid), round2.get(sid)
        errors: list[str] = []
        if not r1:
            errors.append("missing_round1")
        if not r2:
            errors.append("missing_round2")
        if r1:
            errors.extend(f"round1:{reason}" for reason in is_normal_summary(r1, 1, args.min_summary_tokens))
        if r2:
            errors.extend(f"round2:{reason}" for reason in is_normal_summary(r2, 2, args.min_summary_tokens))
        checkpoint_path = source_root / "checkpoints" / f"{sid}.json"
        state: dict[str, Any] | None = None
        if not checkpoint_path.exists():
            errors.append("missing_checkpoint")
        elif r1 and r2:
            state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            errors.extend(f"checkpoint:{reason}" for reason in verify_checkpoint(state, sample, r1, r2))
        if r2 and sid not in reuse:
            errors.append("missing_reuse_state")
        elif r2 and state and reuse[sid].get("round2_summary_sha256") != state.get("compact_state", {}).get("round2_summary_sha256"):
            errors.append("reuse_round2_summary_sha256")

        if errors:
            rejected.append({"stable_sample_id": sid, "dataset_index": dataset_index, "reasons": errors})
            continue
        assert r1 is not None and r2 is not None and state is not None
        selected.append((dataset_index, sample, r1, r2, state))
        if len(selected) == args.count:
            break

    if len(selected) != args.count:
        raise SelectionError(f"Only found {len(selected)} normal samples; requested {args.count}")

    data_dir = destination / "data"
    output_root = destination / "output"
    selected_samples = [sample for _, sample, _, _, _ in selected]
    write_jsonl(data_dir / "compact_only_normal100.jsonl", selected_samples)
    write_jsonl(output_root / "rounds" / "round1.summaries.jsonl", [r1 for _, _, r1, _, _ in selected])
    write_jsonl(output_root / "rounds" / "round2.summaries.jsonl", [r2 for _, _, _, r2, _ in selected])
    write_jsonl(output_root / "reuse" / "compact_states.jsonl", [reuse[sample_id(sample)] for _, sample, _, _, _ in selected])
    for _, sample, _, _, _ in selected:
        sid = sample_id(sample)
        target = output_root / "checkpoints" / f"{sid}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / "checkpoints" / f"{sid}.json", target)

    source_config = source_root / "summary" / "run_config.json"
    if source_config.exists():
        target = destination / "provenance" / "source_run_config.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_config, target)
    manifest_rows = []
    for dataset_index, sample, r1, r2, state in selected:
        manifest_rows.append(
            {
                "stable_sample_id": sample_id(sample),
                "dataset_index": dataset_index,
                "official_id": sample.get("id"),
                "setting": sample.get("setting"),
                "question_type": sample.get("question_type"),
                "sample_sha256": sha256_text(json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
                "checkpoint_sha256": file_sha256(source_root / "checkpoints" / f"{sample_id(sample)}.json"),
                "round1_summary_sha256": r1.get("summary_sha256"),
                "round2_summary_sha256": r2.get("summary_sha256"),
                "tail_sha256": state["compact_state"]["tail_sha256"],
            }
        )
    write_jsonl(destination / "manifest" / "selected_samples.jsonl", manifest_rows)
    manifest = {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "selection": {
            "count": args.count,
            "source_order": f"{args.sample_order}_original_dataset_index",
            "min_summary_tokens": args.min_summary_tokens,
            "requires": [
                "both_rounds_finish_reason_stop",
                "nonempty_non_answer_summary",
                "question_and_retrieval_absent_from_compact",
                "verified_checkpoint_and_tail_provenance",
            ],
        },
        "source": {
            "dataset_path": str(dataset_path),
            "dataset_sha256": file_sha256(dataset_path),
            "output_root": str(source_root),
            "method": METHOD_NAME,
            "method_config_sha256": method_config_sha256(),
            "source_run_config_sha256": file_sha256(source_config) if source_config.exists() else None,
        },
        "selected_index_range": [selected[0][0], selected[-1][0]],
        "selected_dataset_indexes": [index for index, _, _, _, _ in selected],
        "rejected_before_cutoff": rejected,
        "selected_manifest": "manifest/selected_samples.jsonl",
        "dataset": "data/compact_only_normal100.jsonl",
        "answer_output_root": "output",
    }
    write_json(destination / "manifest" / "selection.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--source-output-root", required=True)
    parser.add_argument("--destination-root", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--min-summary-tokens", type=int, default=64)
    parser.add_argument(
        "--sample-order",
        choices=("ascending", "descending"),
        default="ascending",
        help="Scan samples by original dataset index (default: ascending).",
    )
    args = parser.parse_args()
    manifest = build_subset(args)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
