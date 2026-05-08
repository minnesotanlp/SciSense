#!/usr/bin/env python3
"""Aggregate shard-level embedding metric outputs into directory-level tables."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from .embedding_metric_utils import format_float, mean, read_jsonl, safe_diversity


def aggregate_metric(records: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    grouped: Dict[str, Dict[str, object]] = {}
    for record in records:
        directory = str(record["directory"])
        bucket = grouped.setdefault(
            directory,
            {
                "infer_bundle_similarities": [],
                "target_bundle_similarities": [],
                "infer_valid_bundles": 0,
                "target_valid_bundles": 0,
                "skipped_bundles": 0,
            },
        )
        if record.get("status") == "ok":
            kind = str(record["kind"])
            if kind not in {"infer", "target"}:
                raise SystemExit(f"Unexpected kind for ok record: {kind}")
            bucket[f"{kind}_bundle_similarities"].append(float(record["bundle_similarity"]))
            bucket[f"{kind}_valid_bundles"] += 1
        else:
            bucket["skipped_bundles"] += 1

    for bucket in grouped.values():
        infer_similarity = mean(bucket["infer_bundle_similarities"])
        target_similarity = mean(bucket["target_bundle_similarities"])
        overall_similarity = mean([infer_similarity, target_similarity])
        bucket["infer_similarity"] = infer_similarity
        bucket["target_similarity"] = target_similarity
        bucket["overall_similarity"] = overall_similarity
        bucket["infer_diversity"] = safe_diversity(infer_similarity)
        bucket["target_diversity"] = safe_diversity(target_similarity)
        bucket["overall_diversity"] = safe_diversity(overall_similarity)
        bucket["valid_bundles"] = bucket["infer_valid_bundles"] + bucket["target_valid_bundles"]
    return grouped


def load_shard_records(input_dir: Path, metric_name: str, expected_shards: int) -> List[Dict[str, object]]:
    shard_files = sorted(input_dir.glob("*.jsonl"))
    if not shard_files:
        raise SystemExit(f"No shard files found in {input_dir}")
    if expected_shards > 0 and len(shard_files) != expected_shards:
        raise SystemExit(f"Expected {expected_shards} shard files in {input_dir}, found {len(shard_files)}")

    records: List[Dict[str, object]] = []
    seen = set()
    for path in shard_files:
        shard_records = read_jsonl(path)
        if not shard_records:
            raise SystemExit(f"Empty shard file: {path}")
        for record in shard_records:
            if record.get("metric") != metric_name:
                raise SystemExit(f"Unexpected metric in {path}: {record.get('metric')}")
            key = (record["directory"], record["generation_id"], record["kind"])
            if key in seen:
                raise SystemExit(f"Duplicate bundle record detected: {key}")
            seen.add(key)
            records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bertscore-input-dir",
        type=Path,
        default=Path(__file__).parent / "embedding_metric_results" / "bertscore_shards",
    )
    parser.add_argument(
        "--sms-input-dir",
        type=Path,
        default=Path(__file__).parent / "embedding_metric_results" / "sms_shards",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(__file__).parent / "embedding_metric_results" / "embedding_metric_directory_table.csv",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path(__file__).parent / "embedding_metric_results" / "embedding_metric_directory_table.md",
    )
    parser.add_argument("--expected-shards", type=int, default=0, help="0 disables shard-count validation.")
    parser.add_argument("--expected-directories", type=int, default=0, help="0 disables directory-count validation.")
    parser.add_argument("--expected-bundles-per-directory", type=int, default=0, help="0 disables bundle-count validation.")
    args = parser.parse_args()

    bertscore = aggregate_metric(
        load_shard_records(args.bertscore_input_dir, "chunked_bertscore", args.expected_shards)
    )
    sms = aggregate_metric(
        load_shard_records(args.sms_input_dir, "sentence_movers_similarity", args.expected_shards)
    )

    directories = sorted(set(bertscore) | set(sms))
    if args.expected_directories > 0 and len(directories) != args.expected_directories:
        raise SystemExit(f"Expected {args.expected_directories} directories, found {len(directories)}")
    rows = []
    for directory in directories:
        if directory not in bertscore or directory not in sms:
            raise SystemExit(f"Directory mismatch across metrics: {directory}")
        if bertscore[directory]["valid_bundles"] != sms[directory]["valid_bundles"]:
            raise SystemExit(f"Valid bundle mismatch for {directory}")
        if bertscore[directory]["infer_valid_bundles"] != sms[directory]["infer_valid_bundles"]:
            raise SystemExit(f"Infer valid bundle mismatch for {directory}")
        if bertscore[directory]["target_valid_bundles"] != sms[directory]["target_valid_bundles"]:
            raise SystemExit(f"Target valid bundle mismatch for {directory}")
        bundle_total = bertscore[directory]["valid_bundles"] + bertscore[directory]["skipped_bundles"]
        if args.expected_bundles_per_directory > 0 and bundle_total != args.expected_bundles_per_directory:
            raise SystemExit(f"Unexpected total bundle count for {directory}")
        rows.append(
            {
                "directory": directory,
                "bertscore_infer_similarity": bertscore[directory]["infer_similarity"],
                "bertscore_target_similarity": bertscore[directory]["target_similarity"],
                "bertscore_overall_similarity": bertscore[directory]["overall_similarity"],
                "bertscore_infer_diversity": bertscore[directory]["infer_diversity"],
                "bertscore_target_diversity": bertscore[directory]["target_diversity"],
                "bertscore_overall_diversity": bertscore[directory]["overall_diversity"],
                "sms_infer_similarity": sms[directory]["infer_similarity"],
                "sms_target_similarity": sms[directory]["target_similarity"],
                "sms_overall_similarity": sms[directory]["overall_similarity"],
                "sms_infer_diversity": sms[directory]["infer_diversity"],
                "sms_target_diversity": sms[directory]["target_diversity"],
                "sms_overall_diversity": sms[directory]["overall_diversity"],
                "infer_valid_bundles": bertscore[directory]["infer_valid_bundles"],
                "target_valid_bundles": bertscore[directory]["target_valid_bundles"],
                "valid_bundles": bertscore[directory]["valid_bundles"],
                "skipped_bundles": bertscore[directory]["skipped_bundles"],
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "directory",
                "bertscore_infer_similarity",
                "bertscore_target_similarity",
                "bertscore_overall_similarity",
                "bertscore_infer_diversity",
                "bertscore_target_diversity",
                "bertscore_overall_diversity",
                "sms_infer_similarity",
                "sms_target_similarity",
                "sms_overall_similarity",
                "sms_infer_diversity",
                "sms_target_diversity",
                "sms_overall_diversity",
                "infer_valid_bundles",
                "target_valid_bundles",
                "valid_bundles",
                "skipped_bundles",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    with args.output_md.open("w", encoding="utf-8") as handle:
        handle.write(
            "| directory | bs_infer_sim | bs_target_sim | bs_overall_sim | bs_infer_div | bs_target_div | bs_overall_div | sms_infer_sim | sms_target_sim | sms_overall_sim | sms_infer_div | sms_target_div | sms_overall_div | infer_valid_bundles | target_valid_bundles | valid_bundles | skipped_bundles |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['directory']} | {format_float(row['bertscore_infer_similarity'])} | "
                f"{format_float(row['bertscore_target_similarity'])} | {format_float(row['bertscore_overall_similarity'])} | "
                f"{format_float(row['bertscore_infer_diversity'])} | {format_float(row['bertscore_target_diversity'])} | "
                f"{format_float(row['bertscore_overall_diversity'])} | {format_float(row['sms_infer_similarity'])} | "
                f"{format_float(row['sms_target_similarity'])} | {format_float(row['sms_overall_similarity'])} | "
                f"{format_float(row['sms_infer_diversity'])} | {format_float(row['sms_target_diversity'])} | "
                f"{format_float(row['sms_overall_diversity'])} | {row['infer_valid_bundles']} | "
                f"{row['target_valid_bundles']} | {row['valid_bundles']} | {row['skipped_bundles']} |\n"
            )


if __name__ == "__main__":
    main()
