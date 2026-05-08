#!/usr/bin/env python3
"""Build validation dataset PKLs from diversity output files."""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

GROUND_TRUTH_RE = re.compile(r"^ground_truth_(\d+)_(target|infer)\.txt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diversity_root",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs"),
    )
    parser.add_argument(
        "--canonical_model",
        type=str,
        default="Q303-I-Both",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output PKL files.",
    )
    return parser.parse_args()


def collect_ids(model_dir: Path) -> Tuple[List[int], List[int]]:
    target_ids = set()
    infer_ids = set()

    for fp in model_dir.iterdir():
        if not fp.is_file():
            continue
        match = GROUND_TRUTH_RE.match(fp.name)
        if not match:
            continue
        pid = int(match.group(1))
        dtype = match.group(2)
        if dtype == "target":
            target_ids.add(pid)
        else:
            infer_ids.add(pid)

    return sorted(target_ids), sorted(infer_ids)


def make_tuples(ids: Sequence[int], is_inferred: bool) -> List[Tuple[int, bool]]:
    return [(int(pid), bool(is_inferred)) for pid in ids]


def validate_tuple_schema(entries: Iterable[Tuple[int, bool]], expected_flag: bool) -> None:
    for idx, item in enumerate(entries):
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(f"Invalid item at index {idx}: expected 2-tuple, got {item!r}")
        pid, inf = item
        if not isinstance(pid, int):
            raise ValueError(f"Invalid paper_id type at index {idx}: {type(pid)}")
        if not isinstance(inf, bool):
            raise ValueError(f"Invalid is_inferred type at index {idx}: {type(inf)}")
        if inf is not expected_flag:
            raise ValueError(
                f"Unexpected is_inferred at index {idx}: expected {expected_flag}, got {inf}"
            )


def write_pickle(path: Path, obj: object, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> object:
    with open(path, "rb") as f:
        return pickle.load(f)


def main() -> int:
    args = parse_args()

    model_dir = args.diversity_root / args.canonical_model
    if not model_dir.exists() or not model_dir.is_dir():
        raise FileNotFoundError(f"Canonical model directory not found: {model_dir}")

    target_ids, infer_ids = collect_ids(model_dir)
    if not target_ids:
        raise RuntimeError(f"No target IDs found in {model_dir}")
    if not infer_ids:
        raise RuntimeError(f"No infer IDs found in {model_dir}")

    val_target = make_tuples(target_ids, False)
    val_infer = make_tuples(infer_ids, True)
    val_both = val_infer + val_target

    # Validate schema before write
    validate_tuple_schema(val_target, expected_flag=False)
    validate_tuple_schema(val_infer, expected_flag=True)

    out_target = args.out_dir / "val_target.pkl"
    out_infer = args.out_dir / "val_infer.pkl"
    out_both = args.out_dir / "val_both.pkl"

    write_pickle(out_target, val_target, overwrite=args.overwrite)
    write_pickle(out_infer, val_infer, overwrite=args.overwrite)
    write_pickle(out_both, val_both, overwrite=args.overwrite)

    # Re-load and validate persisted content
    persisted_target = load_pickle(out_target)
    persisted_infer = load_pickle(out_infer)
    persisted_both = load_pickle(out_both)
    if not isinstance(persisted_target, list) or not isinstance(persisted_infer, list) or not isinstance(persisted_both, list):
        raise RuntimeError("Persisted PKL content is not list-like")
    validate_tuple_schema(persisted_target, expected_flag=False)
    validate_tuple_schema(persisted_infer, expected_flag=True)

    print("Built validation PKLs from diversity outputs")
    print(f"  canonical_model_dir: {model_dir}")
    print(f"  target_count: {len(target_ids)}")
    print(f"  infer_count: {len(infer_ids)}")
    print(f"  both_count: {len(val_both)}")
    print(f"  out_target: {out_target}")
    print(f"  out_infer: {out_infer}")
    print(f"  out_both: {out_both}")

    if len(target_ids) != 25 or len(infer_ids) != 25:
        print(
            f"WARNING: Expected 25 target and 25 infer IDs from diversity generation, got "
            f"{len(target_ids)} target and {len(infer_ids)} infer.",
            file=sys.stderr,
        )

    print(f"  first_target_ids: {target_ids[:10]}")
    print(f"  first_infer_ids: {infer_ids[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
