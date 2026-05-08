#!/usr/bin/env python3
"""Verify citation-walk diversity generations are 11x baseline diversity generations."""

from pathlib import Path
import argparse
import re
import sys
import ast

BASELINE_ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs")
WALK_ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_walk_outputs")
BASELINE_SUBMIT = Path("/home/jmooney/sciphi-prod/eval/generation/diversity_baseline/submit_diversity_jobs.sh")
WALK_SUBMIT = Path("/home/jmooney/sciphi-prod/eval/generation/diversity_walk/submit_diversity_walk_jobs.sh")


def parse_indices(script_path: Path) -> list[int]:
    text = script_path.read_text(encoding="utf-8")
    list_style = re.search(r"MODELS=\(([^)]*)\)", text)
    if list_style:
        return [int(x) for x in list_style.group(1).split()]

    loop_style = re.search(r"for\s+idx\s+in\s+([^;]+);\s*do", text)
    if not loop_style:
        raise ValueError(f"Could not parse model indices from {script_path}")
    return [int(x) for x in loop_style.group(1).split()]


def parse_walk_steps(script_path: Path) -> list[int]:
    text = script_path.read_text(encoding="utf-8")
    m = re.search(r"for\s+walk_steps\s+in\s+([^;]+);\s*do", text)
    if not m:
        raise ValueError(f"Could not parse walk steps from {script_path}")
    return [int(x) for x in m.group(1).split()]


def parse_model_mapping(py_file: Path) -> dict[int, tuple[str, str]]:
    mod = ast.parse(py_file.read_text(encoding="utf-8"))
    for node in mod.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "model_mapping":
                    return ast.literal_eval(node.value)
    raise ValueError(f"Could not find model_mapping in {py_file}")


def count_generation_files(path: Path) -> int:
    if not path.exists():
        return 0
    return len(list(path.glob("generation_*_sample*.txt")))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_root", type=str, default=str(BASELINE_ROOT))
    parser.add_argument("--walk_root", type=str, default=str(WALK_ROOT))
    parser.add_argument("--expect_ratio", type=int, default=11)
    args = parser.parse_args()

    baseline_root = Path(args.baseline_root)
    walk_root = Path(args.walk_root)

    model_mapping = parse_model_mapping(
        Path("/home/jmooney/sciphi-prod/eval/generation/diversity_walk/gen_diversity_walk_outputs.py")
    )

    baseline_models = parse_indices(BASELINE_SUBMIT)
    walk_models = parse_indices(WALK_SUBMIT)
    walk_steps = parse_walk_steps(WALK_SUBMIT)

    if baseline_models != walk_models:
        print("ERROR: model index sets differ between baseline and walk submit scripts.")
        print(f"baseline: {baseline_models}")
        print(f"walk:     {walk_models}")
        return 1

    expected_steps = list(range(0, args.expect_ratio))
    if walk_steps != expected_steps:
        print(f"ERROR: walk steps are {walk_steps}, expected {expected_steps} for {args.expect_ratio}x.")
        return 1

    rows = []
    baseline_total = 0
    walk_total = 0
    zero_baseline_models = []

    for idx in baseline_models:
        model_name = model_mapping[idx][0]
        base_dir = baseline_root / model_name
        baseline_count = count_generation_files(base_dir)

        walk_count = 0
        for step in walk_steps:
            step_dir = walk_root / f"walk_steps_{step}" / model_name
            walk_count += count_generation_files(step_dir)

        baseline_total += baseline_count
        walk_total += walk_count
        if baseline_count == 0:
            zero_baseline_models.append(model_name)
        rows.append((idx, model_name, baseline_count, walk_count))

    print("model_idx\tmodel\tbaseline_gen\twalk_gen\tratio")
    for idx, model_name, baseline_count, walk_count in rows:
        ratio = (walk_count / baseline_count) if baseline_count > 0 else float("inf")
        print(f"{idx}\t{model_name}\t{baseline_count}\t{walk_count}\t{ratio:.2f}")

    total_ratio = (walk_total / baseline_total) if baseline_total > 0 else float("inf")
    print("-")
    print(f"TOTAL\t-\t{baseline_total}\t{walk_total}\t{total_ratio:.2f}")

    if baseline_total == 0:
        print("ERROR: baseline generation total is zero; cannot validate 11x requirement.")
        return 1
    if zero_baseline_models:
        print("ERROR: one or more baseline model directories have zero generation files:")
        for model_name in zero_baseline_models:
            print(f"  - {model_name}")
        return 1

    expected_total = baseline_total * args.expect_ratio
    if walk_total != expected_total:
        print(
            f"ERROR: walk generation total mismatch. expected={expected_total}, actual={walk_total}"
        )
        return 1

    print(f"PASS: walk generation total is exactly {args.expect_ratio}x baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
