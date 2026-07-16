#!/usr/bin/env python3
"""Build the paired 400-sample AgentLongBench 512K subset."""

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
SELECTION_SEED = 20260709
LENGTH_BUCKET = "512K"

SETTING_ORDER = ("ki-c", "ki-v", "kf-c", "kf-v")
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

# These quotas preserve one half of the official per-setting 512K task
# distribution, with deterministic rounding for odd source counts.
QUOTAS = {
    "c": {
        "count_frequency_tool": 13,
        "find_duplicates_tool": 13,
        "find_target_offsets_tool": 12,
        "count_correctness_env": 12,
        "count_frequency_env": 12,
        "find_round_largest_value_env": 6,
        "weighted_summation_env": 7,
        "intersection": 25,
    },
    "v": {
        "count_frequency_tool": 13,
        "find_duplicates_tool": 13,
        "find_target_offsets_tool": 12,
        "count_correctness_env": 12,
        "count_frequency_env": 7,
        "find_round_largest_value_env": 10,
        "weighted_summation_env": 8,
        "intersection": 25,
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
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text.rstrip() + "\n", encoding="utf-8")
    os.replace(tmp, path)


def decode_jsonl(raw: bytes) -> list[dict[str, Any]]:
    payload = raw.strip()
    if payload and not (payload.startswith(b"{") or payload.startswith(b"[")):
        try:
            payload = base64.b64decode(payload, validate=True)
        except Exception:
            pass
    rows = []
    for line in payload.decode("utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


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


def load_candidates(archive: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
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
    expected = {(setting, task) for setting in SETTING_ORDER for task in TASK_ORDER}
    missing = sorted(expected - set(groups))
    if missing:
        raise RuntimeError(f"Missing 512K groups: {missing}")
    return groups


def sample_key(value: Any) -> str:
    return canonical_json(value)


def index_by_sample_id(rows: list[dict[str, Any]], group_name: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        raw = row["raw"]
        if "sample_id" not in raw:
            raise RuntimeError(f"{group_name} row lacks sample_id")
        key = sample_key(raw["sample_id"])
        if key in indexed:
            raise RuntimeError(f"Duplicate sample_id {key} in {group_name}")
        indexed[key] = row
    return indexed


def select_paired_keys(
    groups: dict[tuple[str, str], list[dict[str, Any]]]
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    selected: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for style in ("c", "v"):
        for task_slug in TASK_ORDER:
            ki = index_by_sample_id(groups[(f"ki-{style}", task_slug)], f"ki-{style}/{task_slug}")
            kf = index_by_sample_id(groups[(f"kf-{style}", task_slug)], f"kf-{style}/{task_slug}")
            if set(ki) != set(kf):
                only_ki = sorted(set(ki) - set(kf))
                only_kf = sorted(set(kf) - set(ki))
                raise RuntimeError(
                    f"KI/KF pairing mismatch for {style}/{task_slug}: "
                    f"only_ki={only_ki[:5]} only_kf={only_kf[:5]}"
                )
            ranked = []
            for key in ki:
                selection_key = sha256_text(
                    f"{SELECTION_SEED}|AgentLongBench|{LENGTH_BUCKET}|{style}|{task_slug}|{key}"
                )
                ranked.append((selection_key, key))
            ranked.sort()
            quota = QUOTAS[style][task_slug]
            if len(ranked) < quota:
                raise RuntimeError(f"Insufficient pairs for {style}/{task_slug}: {len(ranked)} < {quota}")
            selected[(style, task_slug)] = ranked[:quota]
    return selected


def build_outputs(
    groups: dict[tuple[str, str], list[dict[str, Any]]],
    selected: dict[tuple[str, str], list[tuple[str, str]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    indexes = {
        key: index_by_sample_id(rows, f"{key[0]}/{key[1]}")
        for key, rows in groups.items()
    }
    for setting in SETTING_ORDER:
        knowledge, style = setting.split("-", 1)
        for task_slug in TASK_ORDER:
            for rank, (selection_key, key) in enumerate(selected[(style, task_slug)], start=1):
                candidate = indexes[(setting, task_slug)][key]
                raw = candidate["raw"]
                pair_id = sha256_text(f"AgentLongBench|{LENGTH_BUCKET}|{style}|{task_slug}|{key}")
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
                    "stable_sample_id": stable_sample_id,
                    "pair_id": pair_id,
                    "setting": setting,
                    "knowledge_setting": "knowledge_intensive" if knowledge == "ki" else "knowledge_free",
                    "response_style": "concise" if style == "c" else "verbose",
                    "length_bucket": LENGTH_BUCKET,
                    "target_length": LENGTH_BUCKET,
                    "actual_length": LENGTH_BUCKET,
                    "task_type": TASK_NAME[task_slug],
                    "task_slug": task_slug,
                    "task_category": TASK_CATEGORY[task_slug],
                    "source_repo": SOURCE_REPO,
                    "source_revision": SOURCE_REVISION,
                    "source_path": candidate["source_path"],
                    "source_line_index": candidate["source_line_index"],
                    "selection_seed": SELECTION_SEED,
                    "selection_key": selection_key,
                    "selection_rank_within_task": rank,
                    "selection_quota_within_task": QUOTAS[style][task_slug],
                    "quota_fallback": False,
                }
                # Preserve every official field at top level without duplicating
                # the very large messages array under a second `raw` key.
                sample = {**raw, **metadata}
                samples.append(sample)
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
    setting_counts = collections.Counter(row["setting"] for row in samples)
    if setting_counts != collections.Counter({setting: 100 for setting in SETTING_ORDER}):
        raise RuntimeError(f"Unexpected setting counts: {setting_counts}")
    pair_counts = collections.Counter(row["pair_id"] for row in samples)
    if len(pair_counts) != 200 or set(pair_counts.values()) != {2}:
        raise RuntimeError("Expected 200 KI/KF pairs with exactly two rows per pair")
    for pair_id in pair_counts:
        pair = [row for row in samples if row["pair_id"] == pair_id]
        settings = {row["setting"] for row in pair}
        if settings not in ({"ki-c", "kf-c"}, {"ki-v", "kf-v"}):
            raise RuntimeError(f"Invalid pair settings for {pair_id}: {settings}")
        if len({sample_key(row.get("sample_id")) for row in pair}) != 1:
            raise RuntimeError(f"sample_id mismatch in pair {pair_id}")
        if len({row["task_slug"] for row in pair}) != 1:
            raise RuntimeError(f"task mismatch in pair {pair_id}")
    expected_setting_task = {
        setting: QUOTAS[setting[-1]]
        for setting in SETTING_ORDER
    }
    actual_setting_task = nested_counts(samples, ("setting", "task_slug"))
    if actual_setting_task != expected_setting_task:
        raise RuntimeError(
            "Unexpected per-setting task counts: "
            + json.dumps(actual_setting_task, ensure_ascii=False, sort_keys=True)
        )
    return {
        "row_count": len(samples),
        "unique_stable_sample_ids": len(set(stable_ids)),
        "paired_underlying_samples": len(pair_counts),
        "rows_per_pair": 2,
        "setting_counts": dict(setting_counts),
        "task_counts": nested_counts(samples, ("task_slug",)),
        "setting_task_counts": actual_setting_task,
        "category_counts": nested_counts(samples, ("task_category",)),
        "quota_fallback_count": sum(bool(row["quota_fallback"]) for row in samples),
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
    groups = load_candidates(archive)
    print(f"[source] loaded {sum(len(rows) for rows in groups.values())} official 512K rows", flush=True)
    selected = select_paired_keys(groups)
    samples, manifests = build_outputs(groups, selected)
    validation = validate(samples, manifests)

    samples_path = output_dir / "samples.jsonl"
    manifest_path = output_dir / "manifest.jsonl"
    summary_path = output_dir / "selection_summary.json"
    write_jsonl_atomic(samples_path, samples)
    write_jsonl_atomic(manifest_path, manifests)

    summary = {
        "dataset": "AgentLongBench",
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_filename": SOURCE_FILENAME,
        "source_archive_sha256": sha256_file(archive),
        "selection_seed": SELECTION_SEED,
        "length_bucket": LENGTH_BUCKET,
        "selection_policy": "paired KI/KF stratified deterministic hash sampling",
        "quotas": QUOTAS,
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

    checksum_paths = [
        path
        for path in (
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
