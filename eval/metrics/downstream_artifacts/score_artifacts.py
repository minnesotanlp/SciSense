#!/usr/bin/env python3
"""Prepare and aggregate downstream code-generation artifact scores."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

try:
    from eval.common.io import iter_jsonl, write_csv, write_jsonl
    from eval.common.paper_registry import CODEGEN_ARTIFACT_OVERALL_WEIGHTS
except Exception:
    from common.io import iter_jsonl, write_csv, write_jsonl
    from common.paper_registry import CODEGEN_ARTIFACT_OVERALL_WEIGHTS


SUBSCORE_GROUPS = {
    "executability": ["environment_setup", "data_preparation", "experiment_execution", "paper_generation"],
    "scientific_grounding": ["plan_coverage", "citation_coverage"],
    "downstream_utility": ["experimental_quality", "repository_quality", "paper_quality"],
}
UTILITY_WEIGHTS = {"experimental_quality": 0.5, "repository_quality": 0.25, "paper_quality": 0.25}
SNAPSHOT_FILENAMES = {"README.md", "README.txt", "paper.md", "paper.tex", "main.tex", "run.sh", "requirements.txt", "pyproject.toml"}


def normalize(score: float) -> float:
    return (score - 1.0) / 4.0


def weighted_mean(values: Dict[str, float], weights: Dict[str, float]) -> float:
    used = {key: values[key] for key in weights if key in values}
    denom = sum(weights[key] for key in used)
    return sum(used[key] * weights[key] for key in used) / denom if denom else float("nan")


def compute_dimensions(row: Dict[str, object]) -> Dict[str, float]:
    normalized = {key: normalize(float(row[key])) for keys in SUBSCORE_GROUPS.values() for key in keys if key in row and row[key] != ""}
    executability = sum(normalized[key] for key in SUBSCORE_GROUPS["executability"] if key in normalized) / max(
        1, sum(1 for key in SUBSCORE_GROUPS["executability"] if key in normalized)
    )
    scientific_grounding = sum(normalized[key] for key in SUBSCORE_GROUPS["scientific_grounding"] if key in normalized) / max(
        1, sum(1 for key in SUBSCORE_GROUPS["scientific_grounding"] if key in normalized)
    )
    downstream_utility = weighted_mean(normalized, UTILITY_WEIGHTS)
    overall = (
        CODEGEN_ARTIFACT_OVERALL_WEIGHTS["executability"] * executability
        + CODEGEN_ARTIFACT_OVERALL_WEIGHTS["scientific_grounding"] * scientific_grounding
        + CODEGEN_ARTIFACT_OVERALL_WEIGHTS["downstream_utility"] * downstream_utility
    )
    return {
        "executability": executability,
        "scientific_grounding": scientific_grounding,
        "downstream_utility": downstream_utility,
        "overall": overall,
    }


def artifact_prompt(row: Dict[str, object]) -> str:
    artifact_dir = Path(str(row["artifact_dir"]))
    snapshot = artifact_snapshot(artifact_dir)
    return f"""Score the generated research artifact on a 1-5 scale for each field below.

Artifact directory: {artifact_dir}
Condition: {row.get('condition')}
Set id: {row.get('set_id')}

Artifact snapshot:
{snapshot}

Fields:
- environment_setup: can the repository environment be created from included instructions?
- data_preparation: are data fixtures, downloads, or preprocessing steps runnable and clear?
- experiment_execution: do the core experiments run end to end?
- paper_generation: is the workshop paper draft present and buildable/readable?
- plan_coverage: does the artifact implement the supplied research plan?
- citation_coverage: are claims grounded in the supplied cited-work context?
- experimental_quality: are the experiments meaningful for the proposed claim?
- repository_quality: is the code organized, maintainable, and reproducible?
- paper_quality: is the paper coherent, technically specific, and appropriately limited?

Return one JSON object with integer fields only, plus a short rationale string.
"""


def artifact_snapshot(artifact_dir: Path, max_chars: int = 24000) -> str:
    if not artifact_dir.exists():
        return "[artifact directory missing]"

    lines: List[str] = ["Files:"]
    files = [path for path in sorted(artifact_dir.rglob("*")) if path.is_file()]
    for path in files[:200]:
        lines.append(f"- {path.relative_to(artifact_dir)}")

    remaining = max_chars - sum(len(line) + 1 for line in lines)
    for path in files:
        if path.name not in SNAPSHOT_FILENAMES and path.suffix not in {".py", ".sh"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        excerpt = text[: min(len(text), max(0, remaining))]
        if not excerpt:
            continue
        block = f"\n## {path.relative_to(artifact_dir)}\n```\n{excerpt}\n```"
        lines.append(block)
        remaining -= len(block)
        if remaining <= 0:
            lines.append("\n[artifact snapshot truncated]")
            break
    return "\n".join(lines)


def prepare_prompts(manifest: Path, output_jsonl: Path) -> None:
    rows: List[Dict[str, object]] = []
    for row in iter_jsonl(manifest):
        rows.append(
            {
                "set_id": row.get("set_id"),
                "x_id": row.get("x_id"),
                "condition": row.get("condition"),
                "artifact_dir": row.get("artifact_dir"),
                "judge_prompt": artifact_prompt(row),
            }
        )
    write_jsonl(output_jsonl, rows)


def aggregate_scores(scores_jsonl: Path, output_csv: Path) -> None:
    rows: List[Dict[str, object]] = []
    for row in iter_jsonl(scores_jsonl):
        dimensions = compute_dimensions(row)
        rows.append({**row, **dimensions})
    fieldnames = [
        "set_id",
        "x_id",
        "condition",
        "artifact_dir",
        *SUBSCORE_GROUPS["executability"],
        *SUBSCORE_GROUPS["scientific_grounding"],
        *SUBSCORE_GROUPS["downstream_utility"],
        "executability",
        "scientific_grounding",
        "downstream_utility",
        "overall",
    ]
    write_csv(output_csv, rows, fieldnames)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scores-jsonl", type=Path, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepare_prompts(args.manifest, args.output_dir / "artifact_judge_prompts.jsonl")
    if args.scores_jsonl is not None:
        aggregate_scores(args.scores_jsonl, args.output_dir / "artifact_scores.csv")
        print(f"Wrote prompts and aggregated scores to {args.output_dir}")
    else:
        print(f"Wrote artifact scoring prompts to {args.output_dir / 'artifact_judge_prompts.jsonl'}")


if __name__ == "__main__":
    main()
