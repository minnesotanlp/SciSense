#!/usr/bin/env python3
"""Heuristic sensemaking-stage annotation for Target vs Infer trajectories.

The paper uses manual annotation for a subset; this script covers the automatic
frequency analysis over generated plans and deliberately does not attempt to
replace manual annotation.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    from eval.common.io import write_csv, write_json
    from eval.common.paper_registry import DIVERSITY_OUTPUT_ROOT
except Exception:
    from common.io import write_csv, write_json
    from common.paper_registry import DIVERSITY_OUTPUT_ROOT


STAGES = [
    "foraging",
    "shoebox",
    "schema",
    "hypothesis",
    "elaboration",
    "questioning",
    "reframing",
    "presentation",
]

KEYWORDS = {
    "foraging": ["survey", "review", "collect", "identify", "retrieve", "search", "literature"],
    "shoebox": ["cluster", "catalog", "organize", "taxonomy", "group", "index", "database"],
    "schema": ["framework", "model", "mechanism", "construct", "representation", "structure"],
    "hypothesis": ["hypothesis", "predict", "expect", "test whether", "we posit", "we hypothesize"],
    "elaboration": ["extend", "refine", "elaborate", "ablation", "variant", "mechanistic"],
    "questioning": ["question", "unclear", "unknown", "whether", "why", "how does"],
    "reframing": ["reframe", "reinterpret", "alternative", "instead", "challenge", "reconsider"],
    "presentation": ["present", "report", "benchmark", "evaluate", "metric", "result", "paper"],
}

GEN_RE = re.compile(r"^generation_(?P<xid>.+)_(?P<kind>infer|target)_sample(?P<sample>\d+)\.txt$")


def split_blocks(text: str) -> List[str]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n|(?m)^#+\s+", text) if block.strip()]
    return blocks or [text.strip()]


def classify_block(block: str) -> Tuple[str, Dict[str, int]]:
    lower = block.lower()
    scores: Dict[str, int] = {}
    for stage, keywords in KEYWORDS.items():
        scores[stage] = sum(lower.count(keyword) for keyword in keywords)
    best_stage = max(STAGES, key=lambda stage: (scores[stage], -STAGES.index(stage)))
    if scores[best_stage] == 0:
        best_stage = "presentation"
    return best_stage, scores


def iter_generations(base_dir: Path, directories: Iterable[str], max_per_condition: int) -> Iterable[Tuple[str, Path]]:
    for directory in directories:
        dir_path = base_dir / directory
        if not dir_path.is_dir():
            continue
        count = 0
        for path in sorted(dir_path.glob("generation_*_sample*.txt")):
            if GEN_RE.match(path.name) is None:
                continue
            yield directory, path
            count += 1
            if max_per_condition > 0 and count >= max_per_condition:
                break


def annotate_file(directory: str, path: Path) -> List[Dict[str, object]]:
    match = GEN_RE.match(path.name)
    if match is None:
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    rows: List[Dict[str, object]] = []
    for block_index, block in enumerate(split_blocks(text)):
        stage, scores = classify_block(block)
        rows.append(
            {
                "directory": directory,
                "generation_file": str(path),
                "x_id": match.group("xid"),
                "doc_type": match.group("kind"),
                "sample_id": int(match.group("sample")),
                "block_index": block_index,
                "stage": stage,
                "char_count": len(block),
                "keyword_scores": scores,
            }
        )
    return rows


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        counts[(str(row["directory"]), str(row["doc_type"]))][str(row["stage"])] += 1

    summary: List[Dict[str, object]] = []
    for (directory, doc_type), counter in sorted(counts.items()):
        total = sum(counter.values())
        for stage in STAGES:
            count = counter[stage]
            summary.append(
                {
                    "directory": directory,
                    "doc_type": doc_type,
                    "stage": stage,
                    "count": count,
                    "frequency": count / total if total else 0.0,
                    "total_blocks": total,
                }
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=DIVERSITY_OUTPUT_ROOT)
    parser.add_argument("--directories", default="Q32-Target,Q32-Infer")
    parser.add_argument("--max-per-condition", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "stage_annotation_results")
    args = parser.parse_args()

    directories = [item.strip() for item in args.directories.split(",") if item.strip()]
    rows: List[Dict[str, object]] = []
    for directory, path in iter_generations(args.base_dir, directories, args.max_per_condition):
        rows.extend(annotate_file(directory, path))

    long_rows = []
    for row in rows:
        normalized = dict(row)
        normalized["keyword_scores"] = str(normalized["keyword_scores"])
        long_rows.append(normalized)

    long_fields = [
        "directory",
        "generation_file",
        "x_id",
        "doc_type",
        "sample_id",
        "block_index",
        "stage",
        "char_count",
        "keyword_scores",
    ]
    summary = summarize(rows)
    write_csv(args.output_dir / "stage_annotations_long.csv", long_rows, long_fields)
    write_csv(
        args.output_dir / "stage_frequencies.csv",
        summary,
        ["directory", "doc_type", "stage", "count", "frequency", "total_blocks"],
    )
    write_json(args.output_dir / "stage_annotation_summary.json", {"directories": directories, "rows": len(rows)})
    print(f"Wrote {len(rows)} stage annotations to {args.output_dir}")


if __name__ == "__main__":
    main()

