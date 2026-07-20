#!/usr/bin/env python3
"""Materialize a fixed AgentLongBench subset from its selected-ID manifest.

This utility recreates the canonical normal100 JSONL from the full 400-row
512K KI dataset without storing another copy in Git.  It validates stable IDs,
source-order indexes, and the per-sample hashes pinned in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class MaterializationError(RuntimeError):
    """Raised when the source dataset does not match the canonical manifest."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise MaterializationError(f"Missing selection manifest: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    previous_index = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MaterializationError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        sid = str(row.get("stable_sample_id") or "")
        dataset_index = row.get("dataset_index")
        sample_hash = str(row.get("sample_sha256") or "")
        if not sid or sid in seen or not isinstance(dataset_index, int) or dataset_index <= previous_index:
            raise MaterializationError(f"Invalid or unordered manifest row at {path}:{line_number}")
        if len(sample_hash) != 64:
            raise MaterializationError(f"Missing sample SHA-256 at {path}:{line_number}")
        seen.add(sid)
        previous_index = dataset_index
        rows.append(row)
    if not rows:
        raise MaterializationError("Selection manifest is empty")
    return rows


def materialize(dataset_path: Path, manifest_path: Path, output_path: Path, overwrite: bool) -> dict[str, Any]:
    selected = load_manifest(manifest_path)
    if not dataset_path.is_file():
        raise MaterializationError(f"Missing source dataset: {dataset_path}")
    if output_path.exists() and not overwrite:
        raise MaterializationError(f"Output already exists (pass --overwrite): {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected_position = 0
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=output_path.parent) as tmp:
        temporary_path = Path(tmp.name)
        try:
            with dataset_path.open("r", encoding="utf-8") as source:
                source_record_index = 0
                for line in source:
                    if not line.strip() or expected_position == len(selected):
                        continue
                    source_record_index += 1
                    expected = selected[expected_position]
                    if source_record_index != expected["dataset_index"]:
                        continue
                    try:
                        sample = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise MaterializationError(f"Invalid JSON at {dataset_path}:{source_record_index}: {exc}") from exc
                    sid = str(sample.get("stable_sample_id") or "")
                    actual_hash = sha256_text(canonical_json(sample))
                    if sid != expected["stable_sample_id"]:
                        raise MaterializationError(
                            f"Stable ID mismatch at source index {source_record_index}: {sid!r} != {expected['stable_sample_id']!r}"
                        )
                    if actual_hash != expected["sample_sha256"]:
                        raise MaterializationError(
                            f"Sample SHA-256 mismatch at source index {source_record_index}: {actual_hash} != {expected['sample_sha256']}"
                        )
                    tmp.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                    expected_position += 1
            if expected_position != len(selected):
                missing = selected[expected_position]
                raise MaterializationError(
                    f"Source dataset ended before selected index {missing['dataset_index']} ({missing['stable_sample_id']})"
                )
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
    os.replace(temporary_path, output_path)
    return {
        "selected_count": len(selected),
        "source_dataset_sha256": sha256_file(dataset_path),
        "selection_manifest_sha256": sha256_file(manifest_path),
        "output_sha256": sha256_file(output_path),
        "output_path": str(output_path),
    }


def self_test() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        dataset = root / "samples.jsonl"
        rows = [
            {"stable_sample_id": "a", "value": 1},
            {"stable_sample_id": "b", "value": 2},
            {"stable_sample_id": "c", "value": 3},
        ]
        dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest = root / "selected.jsonl"
        manifest.write_text(
            "".join(
                canonical_json(
                    {
                        "stable_sample_id": rows[index - 1]["stable_sample_id"],
                        "dataset_index": index,
                        "sample_sha256": sha256_text(canonical_json(rows[index - 1])),
                    }
                )
                + "\n"
                for index in (1, 3)
            ),
            encoding="utf-8",
        )
        report = materialize(dataset, manifest, root / "normal100.jsonl", overwrite=False)
        if report["selected_count"] != 2 or report["output_sha256"] != sha256_file(root / "normal100.jsonl"):
            raise AssertionError("self-test output mismatch")
    print("self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.dataset_path or not args.selection_manifest or not args.output_path:
        parser.error("--dataset-path, --selection-manifest, and --output-path are required unless --self-test is used")
    print(json.dumps(
        materialize(args.dataset_path, args.selection_manifest, args.output_path, args.overwrite),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
