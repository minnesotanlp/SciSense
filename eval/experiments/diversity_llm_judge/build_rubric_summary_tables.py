#!/usr/bin/env python3
"""Aggregate diversity LLM-judge scores by paper family and condition."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from eval.common.io import write_csv
    from eval.common.paper_registry import parse_family_condition
except Exception:
    from common.io import write_csv
    from common.paper_registry import parse_family_condition

try:
    from .build_llm_judge_tables import load_scores
    from .llm_judge_prompting import RUBRIC_FIELDS
except ImportError:
    from build_llm_judge_tables import load_scores
    from llm_judge_prompting import RUBRIC_FIELDS


METRICS = ["overall_score"] + [field for field, _ in RUBRIC_FIELDS]


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def fmt(value: float) -> str:
    return "NA" if value != value else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores-jsonl",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_instance_scores.jsonl"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_paper_summary.csv"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_paper_summary.md"),
    )
    args = parser.parse_args()

    grouped: Dict[Tuple[str, str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in load_scores(args.scores_jsonl):
        family, condition = parse_family_condition(str(row["directory"]))
        key = (family, condition, str(row["directory"]))
        for metric in METRICS:
            value = row.get(metric)
            if value not in (None, ""):
                grouped[key][metric].append(float(value))

    rows: List[Dict[str, object]] = []
    for family, condition, directory in sorted(grouped):
        metric_values = grouped[(family, condition, directory)]
        row: Dict[str, object] = {
            "family": family,
            "condition": condition,
            "directory": directory,
            "n": len(metric_values.get("overall_score", [])),
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = mean(metric_values.get(metric, []))
        rows.append(row)

    fieldnames = ["family", "condition", "directory", "n"] + [f"{metric}_mean" for metric in METRICS]
    write_csv(args.output_csv, rows, fieldnames)

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    with args.output_md.open("w", encoding="utf-8") as handle:
        handle.write("| family | condition | directory | n | overall | novelty | significance | grounding | soundness | rigor | feasibility | sensemaking | clarity |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['family']} | {row['condition']} | {row['directory']} | {row['n']} | "
                + " | ".join(fmt(float(row[f"{metric}_mean"])) for metric in METRICS)
                + " |\n"
            )
    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()

