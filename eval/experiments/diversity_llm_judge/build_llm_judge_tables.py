#!/usr/bin/env python3
"""
Build wide score tables from llm_judge_instance_scores.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

from .llm_judge_prompting import RUBRIC_FIELDS


METRICS = ["overall_score"] + [field for field, _ in RUBRIC_FIELDS]
INSTANCE_RE = re.compile(r"^(\d+)_(infer|target)_s(\d+)$")


def load_scores(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    required_fields = set(METRICS)
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("status") != "ok":
                continue
            missing = [field for field in required_fields if field not in obj]
            if missing:
                raise RuntimeError(
                    f"Row {line_number} in {path} is missing new-schema score fields: {', '.join(sorted(missing))}"
                )
            rows.append(obj)
    return rows


def instance_sort_key(instance_key: str):
    match = INSTANCE_RE.match(instance_key)
    if not match:
        return (10**18, 9, 10**9, instance_key)
    x_id, doc_type, sample = match.group(1), match.group(2), match.group(3)
    doc_rank = 0 if doc_type == "infer" else 1
    return (int(x_id), doc_rank, int(sample), instance_key)


def write_wide_csv(out_path: Path, directories: List[str], instance_keys: List[str], values: Dict[str, Dict[str, int]]) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["directory"] + instance_keys)
        for directory in directories:
            row = [directory]
            directory_values = values.get(directory, {})
            for key in instance_keys:
                row.append(directory_values.get(key, ""))
            writer.writerow(row)


def write_long_csv(out_path: Path, rows: List[Dict]) -> None:
    fields = [
        "directory",
        "x",
        "doc_type",
        "sample_id",
        "instance_key",
        "overall_score",
        *[field for field, _ in RUBRIC_FIELDS],
        "generation_file",
        "input_file",
        "input_tokens_raw",
        "generation_tokens_raw",
        "input_truncated",
        "generation_truncated",
        "prompt_template_path",
        "prompt_template_hash",
        "rendered_prompt_hash",
        "prompt_hashes",
        "raw_item_responses",
        "timestamp",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            normalized = dict(row)
            for field in ("prompt_hashes", "raw_item_responses"):
                if field in normalized:
                    normalized[field] = json.dumps(normalized[field], ensure_ascii=False, sort_keys=True)
            writer.writerow(normalized)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores-jsonl",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_instance_scores.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs"),
    )
    args = parser.parse_args()

    rows = load_scores(args.scores_jsonl)
    if not rows:
        raise RuntimeError(f"No valid score rows found in {args.scores_jsonl}")

    directories = sorted({row["directory"] for row in rows})
    instance_keys = sorted({row["instance_key"] for row in rows}, key=instance_sort_key)

    for metric in METRICS:
        by_dir: Dict[str, Dict[str, int]] = {}
        for row in rows:
            by_dir.setdefault(row["directory"], {})[row["instance_key"]] = row.get(metric, "")
        out_path = args.output_dir / f"llm_judge_{metric}_wide.csv"
        write_wide_csv(out_path=out_path, directories=directories, instance_keys=instance_keys, values=by_dir)
        print(f"Wrote {out_path}")

    long_path = args.output_dir / "llm_judge_scores_long.csv"
    write_long_csv(long_path, rows)
    print(f"Wrote {long_path}")

    summary = {
        "directories": directories,
        "directory_count": len(directories),
        "instance_column_count": len(instance_keys),
        "metrics": METRICS,
        "scores_jsonl": str(args.scores_jsonl),
    }
    summary_path = args.output_dir / "llm_judge_tables_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
