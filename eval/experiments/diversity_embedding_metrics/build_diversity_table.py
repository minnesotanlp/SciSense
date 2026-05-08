#!/usr/bin/env python3
"""Build a paper-facing diversity table from available metric outputs."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

try:
    from eval.common.io import read_csv, write_csv
    from eval.common.paper_registry import parse_family_condition
except Exception:
    from common.io import read_csv, write_csv
    from common.paper_registry import parse_family_condition

try:
    from .embedding_metric_utils import format_float, mean, read_jsonl, safe_diversity
except ImportError:
    from embedding_metric_utils import format_float, mean, read_jsonl, safe_diversity


def _as_float(value: object) -> float:
    if value in (None, "", "NA", "nan"):
        return float("nan")
    return float(value)


def aggregate_self_bleu(path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    if path is None or not path.exists():
        return {}
    buckets: Dict[str, List[float]] = defaultdict(list)
    for record in read_jsonl(path):
        if record.get("metric") == "self_bleu" and record.get("status") == "ok":
            buckets[str(record["directory"])].append(float(record["bundle_similarity"]))
    return {
        directory: {
            "self_bleu_similarity": mean(values),
            "self_bleu_diversity": safe_diversity(mean(values)),
        }
        for directory, values in buckets.items()
    }


def load_embedding_csv(path: Optional[Path], prefix: str) -> Dict[str, Dict[str, float]]:
    if path is None or not path.exists():
        return {}
    out: Dict[str, Dict[str, float]] = {}
    for row in read_csv(path):
        directory = row.get("directory") or row.get("Checkpoint")
        if not directory:
            continue
        values: Dict[str, float] = {}
        for key, value in row.items():
            if key == "directory":
                continue
            if key == "Mean Pairwise Sim (infer)":
                values[f"{prefix}_infer_similarity"] = _as_float(value)
                values[f"{prefix}_infer_diversity"] = 1.0 - _as_float(value)
                continue
            if key == "Mean Pairwise Sim (target)":
                values[f"{prefix}_target_similarity"] = _as_float(value)
                values[f"{prefix}_target_diversity"] = 1.0 - _as_float(value)
                continue
            if key.endswith("_similarity") or key.endswith("_diversity"):
                values[f"{prefix}_{key}"] = _as_float(value)
        out[directory] = values
    return out


def choose(values: Dict[str, float], *keys: str) -> float:
    for key in keys:
        value = values.get(key)
        if value is not None and not math.isnan(value):
            return value
    return float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    results_dir = Path(__file__).parent / "embedding_metric_results"
    parser.add_argument("--self-bleu-jsonl", type=Path, default=results_dir / "self_bleu.jsonl")
    parser.add_argument("--embedding-csv", type=Path, default=None)
    parser.add_argument("--bertscore-sms-csv", type=Path, default=results_dir / "embedding_metric_directory_table.csv")
    parser.add_argument("--output-csv", type=Path, default=results_dir / "paper_diversity_table.csv")
    parser.add_argument("--output-md", type=Path, default=results_dir / "paper_diversity_table.md")
    args = parser.parse_args()

    self_bleu = aggregate_self_bleu(args.self_bleu_jsonl)
    embedding = load_embedding_csv(args.embedding_csv, "embedding")
    bs_sms = load_embedding_csv(args.bertscore_sms_csv, "")
    directories = sorted(set(self_bleu) | set(embedding) | set(bs_sms))

    rows: List[Dict[str, object]] = []
    for directory in directories:
        family, condition = parse_family_condition(directory)
        values: Dict[str, float] = {}
        values.update(self_bleu.get(directory, {}))
        values.update(embedding.get(directory, {}))
        values.update(bs_sms.get(directory, {}))
        full_embedding_diversity = choose(
            values,
            "embedding_overall_diversity",
            "embedding_diversity",
            "embedding_full_embedding_diversity",
        )
        if math.isnan(full_embedding_diversity):
            infer = values.get("embedding_infer_diversity", float("nan"))
            target = values.get("embedding_target_diversity", float("nan"))
            pair = [value for value in (infer, target) if not math.isnan(value)]
            full_embedding_diversity = sum(pair) / len(pair) if pair else float("nan")
        rows.append(
            {
                "family": family,
                "condition": condition,
                "directory": directory,
                "self_bleu_diversity": choose(values, "self_bleu_diversity"),
                "full_embedding_diversity": full_embedding_diversity,
                "bertscore_diversity": choose(values, "_bertscore_overall_diversity", "bertscore_overall_diversity"),
                "sentence_movers_diversity": choose(values, "_sms_overall_diversity", "sms_overall_diversity"),
            }
        )

    fieldnames = [
        "family",
        "condition",
        "directory",
        "self_bleu_diversity",
        "full_embedding_diversity",
        "bertscore_diversity",
        "sentence_movers_diversity",
    ]
    write_csv(args.output_csv, rows, fieldnames)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    with args.output_md.open("w", encoding="utf-8") as handle:
        handle.write("| family | condition | directory | self_bleu_div | full_embed_div | bertscore_div | sms_div |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['family']} | {row['condition']} | {row['directory']} | "
                f"{format_float(row['self_bleu_diversity'])} | {format_float(row['full_embedding_diversity'])} | "
                f"{format_float(row['bertscore_diversity'])} | {format_float(row['sentence_movers_diversity'])} |\n"
            )
    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
