#!/usr/bin/env python3
"""Build a manifest for downstream code-generation evaluation."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

try:
    from eval.common.io import write_jsonl
    from eval.common.paper_registry import (
        CODEGEN_NUM_SETS,
        DIVERSITY_OUTPUT_ROOT,
        PAPER_CODEGEN_CONDITIONS,
    )
except Exception:
    from common.io import write_jsonl
    from common.paper_registry import CODEGEN_NUM_SETS, DIVERSITY_OUTPUT_ROOT, PAPER_CODEGEN_CONDITIONS


GEN_RE = re.compile(r"^generation_(?P<xid>.+)_(?P<kind>infer|target)_sample(?P<sample>\d+)\.txt$")


def condition_directory(family: str, condition: str) -> str:
    return f"{family}-{condition}"


def first_generation(directory: Path, kind: str = "target", sample: int = 0) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("generation_*_sample*.txt")):
        match = GEN_RE.match(path.name)
        if match is None:
            continue
        if match.group("kind") == kind and int(match.group("sample")) == sample:
            out[match.group("xid")] = path
    return out


def matching_input(directory: Path, xid: str, kind: str) -> Optional[Path]:
    path = directory / f"input_{xid}_{kind}.txt"
    return path if path.exists() else None


def matching_ground_truth(directory: Path, xid: str, kind: str) -> Optional[Path]:
    path = directory / f"ground_truth_{xid}_{kind}.txt"
    return path if path.exists() else None


def choose_set_ids(base_dir: Path, family: str, conditions: List[str], count: int) -> List[str]:
    candidate_sets: List[set[str]] = []
    for condition in conditions:
        directory = base_dir / condition_directory(family, condition)
        candidate_sets.append(set(first_generation(directory).keys()))
    common = set.intersection(*candidate_sets) if candidate_sets else set()
    return sorted(common)[:count]


def build_rows(
    base_dir: Path,
    family: str,
    plan_conditions: List[str],
    set_ids: List[str],
    output_root: Path,
    include_upper_bound: bool,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for set_index, xid in enumerate(set_ids):
        baseline_dir = base_dir / condition_directory(family, plan_conditions[0])
        direct_prompt = matching_input(baseline_dir, xid, "target")
        ground_truth = matching_ground_truth(baseline_dir, xid, "target")
        cited_context = direct_prompt

        rows.append(
            {
                "set_id": set_index,
                "x_id": xid,
                "condition": "No-Plan",
                "prompt_template": "condition_no_plan.txt",
                "plan_path": "",
                "direct_prompt_path": "",
                "cited_context_path": str(cited_context or ""),
                "artifact_dir": str(output_root / f"set_{set_index:02d}" / "No-Plan"),
            }
        )
        rows.append(
            {
                "set_id": set_index,
                "x_id": xid,
                "condition": "Direct-Prompt",
                "prompt_template": "condition_direct_prompt.txt",
                "plan_path": "",
                "direct_prompt_path": str(direct_prompt or ""),
                "cited_context_path": "",
                "artifact_dir": str(output_root / f"set_{set_index:02d}" / "Direct-Prompt"),
            }
        )

        for condition in plan_conditions:
            directory = base_dir / condition_directory(family, condition)
            plan_path = first_generation(directory).get(xid)
            input_path = matching_input(directory, xid, "target")
            rows.append(
                {
                    "set_id": set_index,
                    "x_id": xid,
                    "condition": condition,
                    "prompt_template": "condition_plan.txt",
                    "plan_path": str(plan_path or ""),
                    "direct_prompt_path": "",
                    "cited_context_path": str(input_path or ""),
                    "artifact_dir": str(output_root / f"set_{set_index:02d}" / condition),
                }
            )

        if include_upper_bound:
            rows.append(
                {
                    "set_id": set_index,
                    "x_id": xid,
                    "condition": "Upper-Bound",
                    "prompt_template": "condition_plan.txt",
                    "plan_path": str(ground_truth or ""),
                    "direct_prompt_path": "",
                    "cited_context_path": str(cited_context or ""),
                    "artifact_dir": str(output_root / f"set_{set_index:02d}" / "Upper-Bound"),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=DIVERSITY_OUTPUT_ROOT)
    parser.add_argument("--family", default="Q303-I", help="Directory prefix before -<condition>.")
    parser.add_argument("--conditions", default="None,Infer,Target,Both")
    parser.add_argument("--sets", type=int, default=CODEGEN_NUM_SETS)
    parser.add_argument("--output-root", type=Path, default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/code_generation_artifacts"))
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/code_generation_artifacts/manifest.jsonl"),
    )
    parser.add_argument("--exclude-upper-bound", action="store_true", help="Omit ground-truth upper-bound rows.")
    args = parser.parse_args()

    conditions = [item.strip() for item in args.conditions.split(",") if item.strip()]
    set_ids = choose_set_ids(args.base_dir, args.family, conditions, args.sets)
    rows = build_rows(
        base_dir=args.base_dir,
        family=args.family,
        plan_conditions=conditions,
        set_ids=set_ids,
        output_root=args.output_root,
        include_upper_bound=not args.exclude_upper_bound,
    )
    requested = set(PAPER_CODEGEN_CONDITIONS)
    rows = [row for row in rows if str(row["condition"]) in requested]
    write_jsonl(args.output_manifest, rows)
    print(f"Wrote {len(rows)} manifest rows across {len(set_ids)} sets to {args.output_manifest}")


if __name__ == "__main__":
    main()
