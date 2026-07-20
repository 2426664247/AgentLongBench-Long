#!/usr/bin/env python3
"""Summarize CompactOnly answer-only results for a generated subset bundle."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "p90": round(ordered[round((len(ordered) - 1) * 0.9)], 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-root", required=True)
    args = parser.parse_args()
    root = Path(args.subset_root).resolve()
    samples = read_jsonl(root / "data" / "compact_only_normal100.jsonl")
    if not samples:
        raise SystemExit("No subset samples found")
    expected = {str(sample["stable_sample_id"]) for sample in samples}
    output = root / "output"
    evaluations = {str(row["stable_sample_id"]): row for row in read_jsonl(output / "eval" / "compact_only.eval.jsonl")}
    answers = {str(row["stable_sample_id"]): row for row in read_jsonl(output / "answers" / "compact_only.answers.jsonl")}
    terminals = read_jsonl(output / "status" / "terminal.jsonl")
    failures = [row for row in terminals if row.get("status") == "failed" and str(row.get("stable_sample_id")) in expected]

    by_task: dict[str, dict[str, Any]] = defaultdict(lambda: {"expected": 0, "answered": 0, "exact_correct": 0, "score_sum": 0.0})
    scores: list[float] = []
    exact_correct = 0
    for sample in samples:
        sid = str(sample["stable_sample_id"])
        task = str(sample.get("question_type") or sample.get("task_type") or "")
        group = by_task[task]
        group["expected"] += 1
        result = evaluations.get(sid)
        if result is None:
            continue
        score = float(result.get("score") or 0.0)
        group["answered"] += 1
        group["score_sum"] += score
        group["exact_correct"] += int(bool(result.get("correct")))
        scores.append(score)
        exact_correct += int(bool(result.get("correct")))
    for group in by_task.values():
        group["mean_score"] = round(group.pop("score_sum") / group["expected"], 4)
        group["end_to_end_exact_accuracy"] = round(group["exact_correct"] / group["expected"], 4)

    compact_rows = []
    for name in ("round1.summaries.jsonl", "round2.summaries.jsonl"):
        compact_rows.extend(read_jsonl(output / "rounds" / name))
    compact_ttft = [float(row["summary_timing"]["ttft_sec"]) for row in compact_rows]
    compact_total = [float(row["summary_timing"]["total_sec"]) for row in compact_rows]
    answer_ttft = [float(row["answer_timing"]["ttft_sec"]) for row in answers.values()]
    answer_total = [float(row["answer_timing"]["total_sec"]) for row in answers.values()]
    report = {
        "expected_samples": len(expected),
        "answered_samples": len(evaluations),
        "answer_failures": len(failures),
        "mean_score_end_to_end": round(sum(scores) / len(expected), 4),
        "exact_accuracy_end_to_end": round(exact_correct / len(expected), 4),
        "by_task_type": dict(sorted(by_task.items())),
        "timing_seconds": {
            "compact_ttft": describe(compact_ttft),
            "compact_request_total": describe(compact_total),
            "answer_ttft": describe(answer_ttft),
            "answer_request_total": describe(answer_total),
        },
        "answer_thinking_budget_tokens": sorted({row.get("thinking_budget_tokens") for row in answers.values()}),
        "answer_finish_reasons": {
            reason: sum(row.get("answer_finish_reason") == reason for row in answers.values())
            for reason in sorted({row.get("answer_finish_reason") for row in answers.values()})
        },
        "failed_sample_ids": [str(row.get("stable_sample_id")) for row in failures],
    }
    path = output / "summary" / "subset_evaluation_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
