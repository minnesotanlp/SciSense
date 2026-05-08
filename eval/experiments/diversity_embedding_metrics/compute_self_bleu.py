#!/usr/bin/env python3
"""Compute Self-BLEU diversity over repeated generation bundles."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    from eval.common.paper_registry import DIVERSITY_OUTPUT_ROOT, paper_model_directories
except Exception:
    from common.paper_registry import DIVERSITY_OUTPUT_ROOT, paper_model_directories

try:
    from .embedding_metric_utils import discover_bundles, read_text, validate_bundle, write_jsonl
except ImportError:
    from embedding_metric_utils import discover_bundles, read_text, validate_bundle, write_jsonl


def tokenize(text: str) -> List[str]:
    return [piece for piece in text.lower().split() if piece.strip()]


def ngrams(tokens: Sequence[str], n: int) -> Counter[Tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(0, max(0, len(tokens) - n + 1)))


def modified_precision(candidate: Sequence[str], references: Sequence[Sequence[str]], n: int) -> float:
    cand_counts = ngrams(candidate, n)
    if not cand_counts:
        return 1.0
    max_ref_counts: Counter[Tuple[str, ...]] = Counter()
    for ref in references:
        ref_counts = ngrams(ref, n)
        for gram, count in ref_counts.items():
            if count > max_ref_counts[gram]:
                max_ref_counts[gram] = count
    clipped = sum(min(count, max_ref_counts[gram]) for gram, count in cand_counts.items())
    return (clipped + 1.0) / (sum(cand_counts.values()) + 1.0)


def closest_ref_length(candidate_len: int, ref_lengths: Sequence[int]) -> int:
    return min(ref_lengths, key=lambda length: (abs(length - candidate_len), length))


def sentence_bleu(candidate: str, references: Sequence[str], max_order: int = 4) -> float:
    cand_tokens = tokenize(candidate)
    ref_tokens = [tokenize(ref) for ref in references if ref.strip()]
    if not cand_tokens or not ref_tokens:
        return float("nan")

    precisions = [modified_precision(cand_tokens, ref_tokens, n) for n in range(1, max_order + 1)]
    log_precision = sum(math.log(p) for p in precisions) / max_order
    ref_len = closest_ref_length(len(cand_tokens), [len(ref) for ref in ref_tokens])
    brevity_penalty = 1.0 if len(cand_tokens) > ref_len else math.exp(1.0 - ref_len / max(1, len(cand_tokens)))
    return brevity_penalty * math.exp(log_precision)


def self_bleu(texts: Sequence[str]) -> float:
    scores: List[float] = []
    for idx, text in enumerate(texts):
        refs = [other for j, other in enumerate(texts) if j != idx]
        score = sentence_bleu(text, refs)
        if not math.isnan(score):
            scores.append(score)
    return sum(scores) / len(scores) if scores else float("nan")


def iter_directories(base_dir: Path, directories: Sequence[str]) -> Iterable[Path]:
    for name in directories:
        path = base_dir / name
        if path.is_dir():
            yield path


def build_records(base_dir: Path, directories: Sequence[str], max_bundles: int) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for directory in iter_directories(base_dir, directories):
        bundles, ignored = discover_bundles(directory)
        for item in ignored:
            records.append({"metric": "self_bleu", "status": "ignored_file", **item})

        keys = sorted(bundles.keys())
        if max_bundles > 0:
            keys = keys[:max_bundles]
        for generation_id, kind in keys:
            sample_map = bundles[(generation_id, kind)]
            if not validate_bundle(sample_map):
                records.append(
                    {
                        "metric": "self_bleu",
                        "status": "incomplete_bundle",
                        "directory": directory.name,
                        "generation_id": generation_id,
                        "kind": kind,
                        "sample_indices": sorted(sample_map),
                    }
                )
                continue
            texts = [read_text(sample_map[i]) for i in range(5)]
            similarity = self_bleu(texts)
            records.append(
                {
                    "metric": "self_bleu",
                    "status": "ok",
                    "directory": directory.name,
                    "generation_id": generation_id,
                    "kind": kind,
                    "bundle_similarity": similarity,
                    "bundle_diversity": 1.0 - similarity if not math.isnan(similarity) else float("nan"),
                    "num_samples": len(texts),
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=DIVERSITY_OUTPUT_ROOT)
    parser.add_argument("--directories", default=",".join(paper_model_directories()))
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(__file__).parent / "embedding_metric_results" / "self_bleu.jsonl",
    )
    parser.add_argument("--max-bundles", type=int, default=0, help="0 means all bundles.")
    args = parser.parse_args()

    directories = [item.strip() for item in args.directories.split(",") if item.strip()]
    records = build_records(args.base_dir, directories, args.max_bundles)
    write_jsonl(args.output_jsonl, records)
    ok = sum(1 for record in records if record.get("status") == "ok")
    print(f"Wrote {len(records)} records ({ok} ok bundles) to {args.output_jsonl}")


if __name__ == "__main__":
    main()

