#!/usr/bin/env python3
"""Build the complete AgentLongBench KI-only 512K dataset."""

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
LENGTH_BUCKET = "512K"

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

# Complete official 512K counts. No row is sampled or backfilled.
EXPECTED_COUNTS = {
    "ki-c": {
        "count_frequency_tool": 25,
        "find_duplicates_tool": 25,
        "find_target_offsets_tool": 25,
        "count_correctness_env": 25,
        "count_frequency_env": 23,
        "find_round_largest_value_env": 12,
        "weighted_summation_env": 15,
        "intersection": 50,
    },
    "ki-v": {
        "count_frequency_tool": 25,
        "find_duplicates_tool": 25,
        "find_target_offsets_tool": 25,
        "count_correctness_env": 25,
        "count_frequency_env": 13,
        "find_round_largest_value_env": 20,
        "weighted_summation_env": 17,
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


def normalize_length(text: str) -> str:
    return text.upper().replace("KB", "K")


def load_all_ki_rows(archive: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if not member.isfile() or len(parts) < 5 or parts[0] != "benchmark":
                continue
            setting = parts[1]
            if setting not in SETTING_ORDER or normalize_length(parts[2]) != LENGTH_BUCKET:
                continue
            task_slug = Path(parts[-1]).stem
            if task_slug not in TASK_NAME:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Unable to read {member.name}")
            for line_index, raw in enumerate(decode_jsonl(extracted.read())):
                groups[(setting, task_slug)].append(
                    {
                        "setting": setting,
                        "task_slug": task_slug,
                        "source_path": member.name,
                        "source_line_index": line_index,
                        "raw": raw,
                    }
                )

    expected_groups = {(setting, task) for setting in SETTING_ORDER for task in TASK_ORDER}
    missing = sorted(expected_groups - set(groups))
    unexpected = sorted(set(groups) - expected_groups)
    if missing or unexpected:
        raise RuntimeError(f"Group mismatch: missing={missing} unexpected={unexpected}")
    for setting in SETTING_ORDER:
        for task_slug in TASK_ORDER:
            actual = len(groups[(setting, task_slug)])
            expected = EXPECTED_COUNTS[setting][task_slug]
            if actual != expected:
                raise RuntimeError(
                    f"Official count mismatch for {setting}/{task_slug}: {actual} != {expected}"
                )
    return groups


def build_outputs(
    groups: dict[tuple[str, str], list[dict[str, Any]]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    dataset_index = 0
    for setting in SETTING_ORDER:
        response_style = "concise" if setting.endswith("-c") else "verbose"
        for task_slug in TASK_ORDER:
            for task_row_index, candidate in enumerate(groups[(setting, task_slug)]):
                dataset_index += 1
                raw = candidate["raw"]
                stable_sample_id = sha256_text(
                    "|".join(
                        [
                            "AgentLongBench",
                            candidate["source_path"],
                            str(raw.get("id", raw.get("sample_id"))),
                            str(candidate["source_line_index"]),
                        ]
                    )
                )
                metadata = {
                    "dataset": "AgentLongBench",
                    "dataset_index": dataset_index,
                    "stable_sample_id": stable_sample_id,
                    "setting": setting,
                    "knowledge_setting": "knowledge_intensive",
                    "response_style": response_style,
                    "length_bucket": LENGTH_BUCKET,
                    "target_length": LENGTH_BUCKET,
                    "actual_length": LENGTH_BUCKET,
                    "task_type": TASK_NAME[task_slug],
                    "task_slug": task_slug,
                    "task_category": TASK_CATEGORY[task_slug],
                    "task_row_index": task_row_index,
                    "source_repo": SOURCE_REPO,
                    "source_revision": SOURCE_REVISION,
                    "source_path": candidate["source_path"],
                    "source_line_index": candidate["source_line_index"],
                    "selection_policy": "all_official_rows_no_sampling",
                    "sampling_applied": False,
                    "quota_fallback": False,
                }
                # Preserve every official field at top level without duplicating
                # the very large messages array under a second `raw` key.
                samples.append({**raw, **metadata})
                message_json = canonical_json(raw.get("messages") or [])
                manifests.append(
                    {
                        **metadata,
                        "official_id": raw.get("id"),
                        "official_sample_id": raw.get("sample_id"),
                        "question_type": raw.get("question_type"),
                        "history_message_count": len(raw.get("messages") or []),
                        "history_json_chars": len(message_json),
                        "question_chars": len(str(raw.get("question") or "")),
                        "official_sample_sha256": sha256_text(canonical_json(raw)),
                    }
                )
    return samples, manifests


def nested_counts(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, Any]:
    if len(fields) == 1:
        return dict(sorted(collections.Counter(str(row[fields[0]]) for row in rows).items()))
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        grouped[str(row[fields[0]])].append(row)
    return {key: nested_counts(value, fields[1:]) for key, value in sorted(grouped.items())}


def validate(samples: list[dict[str, Any]], manifests: list[dict[str, Any]]) -> dict[str, Any]:
    if len(samples) != 400 or len(manifests) != 400:
        raise RuntimeError(f"Expected 400 rows, got samples={len(samples)} manifests={len(manifests)}")
    stable_ids = [row["stable_sample_id"] for row in samples]
    if len(set(stable_ids)) != 400:
        raise RuntimeError("stable_sample_id values are not unique")
    if any(row["knowledge_setting"] != "knowledge_intensive" for row in samples):
        raise RuntimeError("Non-KI row found")
    if any(row["setting"] not in SETTING_ORDER for row in samples):
        raise RuntimeError("Unexpected setting found")
    setting_counts = collections.Counter(row["setting"] for row in samples)
    if setting_counts != collections.Counter({"ki-c": 200, "ki-v": 200}):
        raise RuntimeError(f"Unexpected setting counts: {setting_counts}")
    actual_setting_task = nested_counts(samples, ("setting", "task_slug"))
    if actual_setting_task != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected task counts: {actual_setting_task}")
    if any(row["sampling_applied"] or row["quota_fallback"] for row in samples):
        raise RuntimeError("Sampling or fallback flag found")
    return {
        "row_count": 400,
        "unique_stable_sample_ids": 400,
        "knowledge_setting_counts": {"knowledge_intensive": 400},
        "setting_counts": dict(setting_counts),
        "task_counts": nested_counts(samples, ("task_slug",)),
        "setting_task_counts": actual_setting_task,
        "category_counts": nested_counts(samples, ("task_category",)),
        "sampling_applied": False,
        "quota_fallback_count": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Local path to the official benchmark.tar.gz")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = resolve_archive(args.archive)
    print(f"[source] {archive}", flush=True)
    groups = load_all_ki_rows(archive)
    print(f"[source] loaded {sum(len(rows) for rows in groups.values())} official KI 512K rows", flush=True)
    samples, manifests = build_outputs(groups)
    validation = validate(samples, manifests)

    samples_path = output_dir / "samples.jsonl"
    manifest_path = output_dir / "manifest.jsonl"
    summary_path = output_dir / "dataset_summary.json"
    write_jsonl_atomic(samples_path, samples)
    write_jsonl_atomic(manifest_path, manifests)

    summary = {
        "dataset": "AgentLongBench",
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_filename": SOURCE_FILENAME,
        "source_archive_sha256": sha256_file(archive),
        "length_bucket": LENGTH_BUCKET,
        "knowledge_setting": "knowledge_intensive",
        "included_settings": list(SETTING_ORDER),
        "sampling_applied": False,
        "selection_policy": "all official KI-C and KI-V rows in the 512K bucket",
        "expected_counts": EXPECTED_COUNTS,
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

    legacy_summary = output_dir / "selection_summary.json"
    if legacy_summary.exists():
        legacy_summary.unlink()

    checksum_paths = [
        path
        for path in (
            output_dir / ".gitattributes",
            output_dir / ".gitignore",
            output_dir / "README.md",
            output_dir / "build_dataset.py",
            samples_path,
            manifest_path,
            summary_path,
        )
        if path.is_file()
    ]
    checksum_text = "\n".join(f"{sha256_file(path)}  {path.name}" for path in checksum_paths)
    write_text_atomic(output_dir / "SHA256SUMS.txt", checksum_text)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] wrote {output_dir}", flush=True)


if __name__ == "__main__":
    main()
