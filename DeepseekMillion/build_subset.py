#!/usr/bin/env python3
"""Build a reproducible 100-row AgentLongBench 1M KI subset."""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import os
from pathlib import Path
import tarfile
from typing import Any, Iterable


SOURCE_REPO = "ign1s/AgentLongBench"
SOURCE_REVISION = "7c32c2520a777ea51e3a8dcf9d94d524523be12f"
SOURCE_FILENAME = "benchmark.tar.gz"
SOURCE_ARCHIVE_SHA256 = "5414f8fc051ff0421cc7e8e09380b037ea1c4d6b0c6e8d5f94e87902aeb69d30"
LENGTH_BUCKET = "1M"
SUBSET_SIZE = 100
SELECTION_SEED = "deepseek-million-agentlongbench-1m-ki-v1"

SETTING_ORDER = ("ki-c", "ki-v")
TASK_ORDER = (
    "count_frequency_tool",
    "find_duplicates_tool",
    "find_target_offsets_tool",
    "count_correctness_env",
    "count_frequency_env",
    "find_round_largest_value_env",
    "weighted_summation_env",
    "intersection",
)

TASK_NAME = {
    "count_frequency_tool": "Count Frequency(Tool)",
    "find_duplicates_tool": "Find Duplicates(Tool)",
    "find_target_offsets_tool": "Find Target Offsets(Tool)",
    "count_correctness_env": "Count Correctness(Env)",
    "count_frequency_env": "Count Frequency(Env)",
    "find_round_largest_value_env": "Find Round with Largest Value(Env)",
    "weighted_summation_env": "Weighted Summation(Env)",
    "intersection": "Intersection",
}

TASK_CATEGORY = {
    "count_frequency_tool": "tool_response",
    "find_duplicates_tool": "tool_response",
    "find_target_offsets_tool": "tool_response",
    "count_correctness_env": "env_response",
    "count_frequency_env": "env_response",
    "find_round_largest_value_env": "env_response",
    "weighted_summation_env": "env_response",
    "intersection": "final_guess",
}

EXPECTED_COUNTS = {
    "ki-c": {
        "count_frequency_tool": 25,
        "find_duplicates_tool": 25,
        "find_target_offsets_tool": 25,
        "count_correctness_env": 25,
        "count_frequency_env": 21,
        "find_round_largest_value_env": 17,
        "weighted_summation_env": 12,
        "intersection": 50,
    },
    "ki-v": {
        "count_frequency_tool": 25,
        "find_duplicates_tool": 25,
        "find_target_offsets_tool": 25,
        "count_correctness_env": 25,
        "count_frequency_env": 17,
        "find_round_largest_value_env": 18,
        "weighted_summation_env": 15,
        "intersection": 50,
    },
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json_line(row) + "\n")
    os.replace(tmp, path)


def write_json_atomic(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.rstrip() + "\n")
    os.replace(tmp, path)


def decode_jsonl(raw: bytes) -> list[dict[str, Any]]:
    payload = raw.strip()
    if payload and not (payload.startswith(b"{") or payload.startswith(b"[")):
        try:
            payload = base64.b64decode(payload, validate=True)
        except Exception:
            pass
    return [
        json.loads(line)
        for line in payload.decode("utf-8", errors="replace").splitlines()
        if line.strip()
    ]


def resolve_archive(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "No --archive was supplied and huggingface_hub is unavailable. "
            "Install huggingface_hub or pass the local benchmark.tar.gz path."
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=SOURCE_REPO,
            repo_type="dataset",
            filename=SOURCE_FILENAME,
            revision=SOURCE_REVISION,
        )
    ).resolve()


def proportional_quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {task: counts[task] * target / total for task in TASK_ORDER}
    quotas = {task: int(exact[task]) for task in TASK_ORDER}
    remaining = target - sum(quotas.values())
    remainder_order = sorted(
        TASK_ORDER,
        key=lambda task: (-(exact[task] - quotas[task]), TASK_ORDER.index(task)),
    )
    for task in remainder_order[:remaining]:
        quotas[task] += 1
    return quotas


def source_dataset_offsets() -> dict[tuple[str, str], int]:
    offsets: dict[tuple[str, str], int] = {}
    next_index = 1
    for setting in SETTING_ORDER:
        for task in TASK_ORDER:
            offsets[(setting, task)] = next_index
            next_index += EXPECTED_COUNTS[setting][task]
    if next_index != 401:
        raise RuntimeError(f"Expected 400 source rows, got {next_index - 1}")
    return offsets


def load_selected_rows(
    archive: Path,
    quotas: dict[tuple[str, str], int],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    selected: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_groups: set[tuple[str, str]] = set()
    offsets = source_dataset_offsets()

    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if (
                not member.isfile()
                or len(parts) < 5
                or parts[0] != "benchmark"
                or parts[1] not in SETTING_ORDER
                or parts[2].upper() != LENGTH_BUCKET
            ):
                continue
            setting = parts[1]
            task = Path(parts[-1]).stem
            if task not in TASK_ORDER:
                continue
            group = (setting, task)
            if group in seen_groups:
                raise RuntimeError(f"Duplicate source group: {group}")
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Unable to read {member.name}")
            raw_rows = decode_jsonl(extracted.read())
            expected = EXPECTED_COUNTS[setting][task]
            if len(raw_rows) != expected:
                raise RuntimeError(
                    f"Official count mismatch for {setting}/{task}: "
                    f"{len(raw_rows)} != {expected}"
                )

            candidates: list[dict[str, Any]] = []
            for source_line_index, raw in enumerate(raw_rows):
                stable_sample_id = sha256_text(
                    "|".join(
                        [
                            "AgentLongBench",
                            member.name,
                            str(raw.get("id", raw.get("sample_id"))),
                            str(source_line_index),
                        ]
                    )
                )
                candidates.append(
                    {
                        "raw": raw,
                        "source_path": member.name,
                        "source_line_index": source_line_index,
                        "source_dataset_index": offsets[group] + source_line_index,
                        "stable_sample_id": stable_sample_id,
                        "selection_score": sha256_text(
                            f"{SELECTION_SEED}|{stable_sample_id}"
                        ),
                    }
                )

            ranked = sorted(
                candidates,
                key=lambda row: (row["selection_score"], row["source_line_index"]),
            )
            chosen = ranked[: quotas[group]]
            for selection_rank, row in enumerate(chosen, start=1):
                row["selection_rank_within_group"] = selection_rank
            selected[group] = sorted(chosen, key=lambda row: row["source_line_index"])
            seen_groups.add(group)

    expected_groups = {(setting, task) for setting in SETTING_ORDER for task in TASK_ORDER}
    missing = sorted(expected_groups - seen_groups)
    unexpected = sorted(seen_groups - expected_groups)
    if missing or unexpected:
        raise RuntimeError(f"Group mismatch: missing={missing} unexpected={unexpected}")
    return selected


def build_outputs(
    selected: dict[tuple[str, str], list[dict[str, Any]]],
    quotas: dict[tuple[str, str], int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []

    for setting in SETTING_ORDER:
        response_style = "concise" if setting == "ki-c" else "verbose"
        for task in TASK_ORDER:
            group = (setting, task)
            rows = selected[group]
            if len(rows) != quotas[group]:
                raise RuntimeError(f"Selection quota mismatch for {group}")
            for row in rows:
                raw = row["raw"]
                subset_index = len(samples) + 1
                official_sample_sha256 = sha256_text(canonical_json(raw))
                metadata = {
                    "dataset": "AgentLongBench",
                    "subset": "DeepseekMillion",
                    "dataset_index": subset_index,
                    "source_dataset_index": row["source_dataset_index"],
                    "stable_sample_id": row["stable_sample_id"],
                    "setting": setting,
                    "knowledge_setting": "knowledge_intensive",
                    "response_style": response_style,
                    "length_bucket": LENGTH_BUCKET,
                    "target_length": LENGTH_BUCKET,
                    "actual_length": LENGTH_BUCKET,
                    "task_type": TASK_NAME[task],
                    "task_slug": task,
                    "task_category": TASK_CATEGORY[task],
                    "source_repo": SOURCE_REPO,
                    "source_revision": SOURCE_REVISION,
                    "source_path": row["source_path"],
                    "source_line_index": row["source_line_index"],
                    "selection_policy": "proportional_stratified_sha256_rank",
                    "selection_seed": SELECTION_SEED,
                    "selection_rank_within_group": row["selection_rank_within_group"],
                    "sampling_applied": True,
                    "quota_fallback": False,
                    "official_sample_sha256": official_sample_sha256,
                }
                samples.append({**raw, **metadata})
                manifests.append(
                    {
                        **metadata,
                        "official_id": raw.get("id"),
                        "official_sample_id": raw.get("sample_id"),
                        "question_type": raw.get("question_type"),
                        "history_message_count": len(raw.get("messages") or []),
                        "history_json_chars": len(canonical_json(raw.get("messages") or [])),
                        "question_chars": len(str(raw.get("question") or "")),
                        "selection_score": row["selection_score"],
                    }
                )
    return samples, manifests


def nested_counts(rows: list[dict[str, Any]], first: str, second: str) -> dict[str, Any]:
    result: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for row in rows:
        result[str(row[first])][str(row[second])] += 1
    return {
        outer: dict(sorted(inner.items()))
        for outer, inner in sorted(result.items())
    }


def validate(
    samples: list[dict[str, Any]],
    manifests: list[dict[str, Any]],
    quotas: dict[tuple[str, str], int],
) -> dict[str, Any]:
    if len(samples) != SUBSET_SIZE or len(manifests) != SUBSET_SIZE:
        raise RuntimeError(
            f"Expected {SUBSET_SIZE} rows, got samples={len(samples)} "
            f"manifest={len(manifests)}"
        )
    sample_ids = [row["stable_sample_id"] for row in samples]
    manifest_ids = [row["stable_sample_id"] for row in manifests]
    if len(set(sample_ids)) != SUBSET_SIZE:
        raise RuntimeError("stable_sample_id values are not unique")
    if sample_ids != manifest_ids:
        raise RuntimeError("samples and manifest are not in identical ID order")
    if [row["dataset_index"] for row in samples] != list(range(1, SUBSET_SIZE + 1)):
        raise RuntimeError("dataset_index is not contiguous from 1 to 100")
    if any("/1M/" not in row["source_path"].replace("\\", "/") for row in samples):
        raise RuntimeError("A selected row did not come from the official 1M path")
    if any(row["knowledge_setting"] != "knowledge_intensive" for row in samples):
        raise RuntimeError("A non-KI row was selected")
    if any(row["quota_fallback"] for row in samples):
        raise RuntimeError("Unexpected quota fallback")

    actual_group_counts = collections.Counter(
        (row["setting"], row["task_slug"]) for row in samples
    )
    if actual_group_counts != collections.Counter(quotas):
        raise RuntimeError(
            f"Selected group counts do not match quotas: "
            f"{actual_group_counts} != {quotas}"
        )

    return {
        "row_count": len(samples),
        "manifest_row_count": len(manifests),
        "unique_stable_sample_ids": len(set(sample_ids)),
        "sample_manifest_id_order_equal": sample_ids == manifest_ids,
        "all_source_paths_are_1m": True,
        "knowledge_setting_counts": dict(
            sorted(collections.Counter(row["knowledge_setting"] for row in samples).items())
        ),
        "setting_counts": dict(
            sorted(collections.Counter(row["setting"] for row in samples).items())
        ),
        "task_counts": dict(
            sorted(collections.Counter(row["task_slug"] for row in samples).items())
        ),
        "category_counts": dict(
            sorted(collections.Counter(row["task_category"] for row in samples).items())
        ),
        "setting_task_counts": nested_counts(samples, "setting", "task_slug"),
        "source_dataset_index_min": min(row["source_dataset_index"] for row in samples),
        "source_dataset_index_max": max(row["source_dataset_index"] for row in samples),
        "sampling_applied": True,
        "quota_fallback_count": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        help="Optional local AgentLongBench benchmark.tar.gz; otherwise use HF cache/download",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory (default: script directory)",
    )
    args = parser.parse_args()

    archive = resolve_archive(args.archive)
    archive_sha256 = sha256_file(archive)
    if archive_sha256 != SOURCE_ARCHIVE_SHA256:
        raise RuntimeError(
            f"Source archive SHA256 mismatch: {archive_sha256} != {SOURCE_ARCHIVE_SHA256}"
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_setting_target = SUBSET_SIZE // len(SETTING_ORDER)
    setting_quotas = {
        setting: proportional_quotas(EXPECTED_COUNTS[setting], per_setting_target)
        for setting in SETTING_ORDER
    }
    quotas = {
        (setting, task): setting_quotas[setting][task]
        for setting in SETTING_ORDER
        for task in TASK_ORDER
    }

    selected = load_selected_rows(archive, quotas)
    samples, manifests = build_outputs(selected, quotas)
    validation = validate(samples, manifests, quotas)

    samples_path = output_dir / "samples.jsonl"
    manifest_path = output_dir / "manifest.jsonl"
    summary_path = output_dir / "dataset_summary.json"
    checksums_path = output_dir / "SHA256SUMS.txt"

    write_jsonl_atomic(samples_path, samples)
    write_jsonl_atomic(manifest_path, manifests)

    summary = {
        "dataset": "AgentLongBench",
        "subset": "DeepseekMillion",
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_filename": SOURCE_FILENAME,
        "source_archive_sha256": archive_sha256,
        "length_bucket": LENGTH_BUCKET,
        "length_semantics": "official AgentLongBench bucket; DeepSeek tokenizer not yet measured",
        "knowledge_setting": "knowledge_intensive",
        "included_settings": list(SETTING_ORDER),
        "source_row_count": sum(sum(counts.values()) for counts in EXPECTED_COUNTS.values()),
        "selected_row_count": SUBSET_SIZE,
        "selection_policy": "proportional stratification by setting and task, then SHA256 rank",
        "selection_seed": SELECTION_SEED,
        "source_counts": EXPECTED_COUNTS,
        "selection_quotas": setting_quotas,
        "validation": validation,
        "artifacts": {
            "samples.jsonl": {
                "bytes": samples_path.stat().st_size,
                "sha256": sha256_file(samples_path),
            },
            "manifest.jsonl": {
                "bytes": manifest_path.stat().st_size,
                "sha256": sha256_file(manifest_path),
            },
        },
    }
    write_json_atomic(summary_path, summary)

    checksum_files = [
        output_dir / "samples.jsonl",
        output_dir / "manifest.jsonl",
        output_dir / "dataset_summary.json",
        output_dir / "build_subset.py",
        output_dir / "README.md",
        output_dir / ".gitattributes",
    ]
    write_text_atomic(
        checksums_path,
        "\n".join(f"{sha256_file(path)}  {path.name}" for path in checksum_files),
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
