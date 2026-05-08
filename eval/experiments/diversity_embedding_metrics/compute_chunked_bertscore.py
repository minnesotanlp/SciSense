#!/usr/bin/env python3
"""Compute chunked BERTScore similarities for one directory shard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .embedding_metric_utils import (
    chunk_text_by_sentences,
    discover_bundles,
    mean,
    read_text,
    safe_diversity,
    shard_items,
    sorted_bundle_keys,
    validate_bundle,
    write_jsonl,
)


def import_bertscore():
    try:
        from bert_score import score as bert_score
    except ImportError as exc:
        raise SystemExit(
            "bert_score is required. Install it in the job environment, e.g. "
            "`python -m pip install --user bert-score transformers torch`."
        ) from exc
    return bert_score


def pair_indices(n_items: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(n_items) for j in range(i + 1, n_items)]


def weighted_directional_similarity(score_matrix: List[List[float]], source_weights: Sequence[int]) -> float:
    total_weight = sum(source_weights)
    if total_weight <= 0:
        return 0.0
    total = 0.0
    for row, weight in zip(score_matrix, source_weights):
        total += max(row) * weight if row else 0.0
    return total / total_weight


def score_matrix_similarity(score_matrix: List[List[float]], weights_a: Sequence[int], weights_b: Sequence[int]) -> Dict[str, object]:
    if sum(weights_a) == 0 or sum(weights_b) == 0:
        return {
            "similarity": 0.0,
            "chunk_count_a": len(score_matrix),
            "chunk_count_b": len(score_matrix[0]) if score_matrix else 0,
            "token_count_a": sum(weights_a),
            "token_count_b": sum(weights_b),
        }

    ab = weighted_directional_similarity(score_matrix, weights_a)
    transpose = list(map(list, zip(*score_matrix))) if score_matrix else []
    ba = weighted_directional_similarity(transpose, weights_b)
    return {
        "similarity": (ab + ba) / 2.0,
        "chunk_count_a": len(score_matrix),
        "chunk_count_b": len(score_matrix[0]) if score_matrix else 0,
        "token_count_a": sum(weights_a),
        "token_count_b": sum(weights_b),
    }


def score_bundle(
    bert_score_fn,
    docs: List[List[Dict[str, object]]],
    model_type: str,
    batch_size: int,
    device: str,
) -> List[Dict[str, object]]:
    candidates: List[str] = []
    references: List[str] = []
    pair_entries: List[Tuple[int, int, int]] = []
    doc_pairs = pair_indices(len(docs))
    matrices: List[List[List[float]]] = []

    for left, right in doc_pairs:
        matrices.append([[0.0 for _ in range(len(docs[right]))] for _ in range(len(docs[left]))])
        for chunk_i, chunk_a in enumerate(docs[left]):
            for chunk_j, chunk_b in enumerate(docs[right]):
                candidates.append(str(chunk_a["text"]))
                references.append(str(chunk_b["text"]))
                pair_entries.append((len(matrices) - 1, chunk_i, chunk_j))

    if not candidates:
        return []

    _, _, f1 = bert_score_fn(
        candidates,
        references,
        model_type=model_type,
        batch_size=batch_size,
        device=device,
        verbose=False,
        lang="en",
        rescale_with_baseline=False,
    )

    for (pair_idx, chunk_i, chunk_j), value in zip(pair_entries, f1.tolist()):
        matrices[pair_idx][chunk_i][chunk_j] = float(value)

    pair_scores: List[Dict[str, object]] = []
    for pair_idx, (left, right) in enumerate(doc_pairs):
        weights_a = [int(chunk["token_count"]) for chunk in docs[left]]
        weights_b = [int(chunk["token_count"]) for chunk in docs[right]]
        pair_scores.append(
            {
                "sample_left": left,
                "sample_right": right,
                **score_matrix_similarity(matrices[pair_idx], weights_a, weights_b),
            }
        )
    return pair_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--directory-name", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--chunk-token-budget", type=int, default=256)
    parser.add_argument("--bert-score-model", default="microsoft/deberta-xlarge-mnli")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required. Install it in the job environment, e.g. "
            "`python -m pip install --user transformers`."
        ) from exc

    bert_score_fn = import_bertscore()
    tokenizer = AutoTokenizer.from_pretrained(args.bert_score_model)

    directory = args.base_dir / args.directory_name
    if not directory.is_dir():
        raise SystemExit(f"Directory not found: {directory}")

    bundles, ignored = discover_bundles(directory)
    shard_keys = shard_items(sorted_bundle_keys(bundles), args.shard_index, args.num_shards)
    skipped = 0
    records: List[Dict[str, object]] = []

    for generation_id, kind in shard_keys:
        sample_map = bundles[(generation_id, kind)]
        if not validate_bundle(sample_map):
            skipped += 1
            records.append(
                {
                    "metric": "chunked_bertscore",
                    "directory": directory.name,
                    "generation_id": generation_id,
                    "kind": kind,
                    "shard_index": args.shard_index,
                    "num_shards": args.num_shards,
                    "status": "skipped_incomplete_bundle",
                    "present_samples": sorted(sample_map.keys()),
                }
            )
            continue

        docs = []
        for sample_index in range(5):
            text = read_text(sample_map[sample_index])
            docs.append(chunk_text_by_sentences(text, tokenizer, args.chunk_token_budget))

        pair_scores = score_bundle(
            bert_score_fn,
            docs,
            model_type=args.bert_score_model,
            batch_size=args.batch_size,
            device=args.device,
        )
        similarity = mean([float(item["similarity"]) for item in pair_scores])
        chunk_counts = [len(doc) for doc in docs]
        token_counts = [sum(int(chunk["token_count"]) for chunk in doc) for doc in docs]
        records.append(
            {
                "metric": "chunked_bertscore",
                "directory": directory.name,
                "generation_id": generation_id,
                "kind": kind,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "status": "ok",
                "pair_scores": pair_scores,
                "bundle_similarity": similarity,
                "bundle_diversity": safe_diversity(similarity),
                "chunk_count_stats": {
                    "min": min(chunk_counts),
                    "max": max(chunk_counts),
                    "mean": mean(chunk_counts),
                },
                "token_count_stats": {
                    "min": min(token_counts),
                    "max": max(token_counts),
                    "mean": mean(token_counts),
                },
                "ignored_txt_files": [item["filename"] for item in ignored],
                "config": {
                    "bert_score_model": args.bert_score_model,
                    "chunk_token_budget": args.chunk_token_budget,
                    "batch_size": args.batch_size,
                    "device": args.device,
                    "aggregation": "symmetric length-weighted max over chunk-pair BERTScore F1",
                },
            }
        )

    sys.stderr.write(
        f"{directory.name}: total_bundles={len(bundles)} shard_bundles={len(shard_keys)} skipped={skipped}\n"
    )
    write_jsonl(args.output_jsonl, records)
    sys.stderr.write(f"Wrote {args.output_jsonl}\n")


if __name__ == "__main__":
    main()
