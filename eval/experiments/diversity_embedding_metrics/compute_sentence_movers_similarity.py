#!/usr/bin/env python3
"""Compute Sentence Mover's Similarity for one directory shard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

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


def import_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is required. Install it in the job environment, e.g. "
            "`python -m pip install --user sentence-transformers`."
        ) from exc
    return SentenceTransformer


def pair_indices(n_items: int):
    for i in range(n_items):
        for j in range(i + 1, n_items):
            yield i, j


def normalize_rows(vectors):
    import numpy as np

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def compute_cost_matrix(emb_a, emb_b):
    import numpy as np

    sims = emb_a @ emb_b.T
    sims = np.clip(sims, -1.0, 1.0)
    return 1.0 - sims


def solve_transport(cost_matrix, weights_a, weights_b) -> float:
    try:
        import ot

        return float(ot.emd2(weights_a, weights_b, cost_matrix))
    except ImportError:
        pass

    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError as exc:
        raise SystemExit(
            "Sentence Mover's Similarity requires POT (`ot`) or scipy for transport solving. "
            "Install one of them in the job environment, e.g. `python -m pip install --user POT scipy`."
        ) from exc

    n_rows, n_cols = cost_matrix.shape
    c = cost_matrix.reshape(-1)
    a_eq = []
    b_eq = []
    for i in range(n_rows):
        row = np.zeros(n_rows * n_cols)
        for j in range(n_cols):
            row[i * n_cols + j] = 1.0
        a_eq.append(row)
        b_eq.append(weights_a[i])
    for j in range(n_cols):
        col = np.zeros(n_rows * n_cols)
        for i in range(n_rows):
            col[i * n_cols + j] = 1.0
        a_eq.append(col)
        b_eq.append(weights_b[j])

    result = linprog(
        c=c,
        A_eq=np.array(a_eq),
        b_eq=np.array(b_eq),
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Transport solve failed: {result.message}")
    return float(result.fun)


def encode_document_chunks(model, doc_chunks: List[Dict[str, object]]) -> Dict[str, object]:
    texts = [str(chunk["text"]) for chunk in doc_chunks]
    if not texts:
        texts = [""]
    weights = [max(int(chunk["token_count"]), 1) for chunk in doc_chunks] or [0]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return {
        "chunks": doc_chunks,
        "weights": weights,
        "embeddings": normalize_rows(embeddings),
    }


def document_pair_similarity(doc_a: Dict[str, object], doc_b: Dict[str, object]) -> Dict[str, object]:
    import numpy as np

    lengths_a = np.array(doc_a["weights"], dtype=float)
    lengths_b = np.array(doc_b["weights"], dtype=float)

    if sum(lengths_a) == 0 or sum(lengths_b) == 0:
        return {
            "similarity": 0.0,
            "transport_cost": 1.0,
            "chunk_count_a": len(doc_a["chunks"]),
            "chunk_count_b": len(doc_b["chunks"]),
            "token_count_a": 0,
            "token_count_b": 0,
        }

    cost_matrix = compute_cost_matrix(doc_a["embeddings"], doc_b["embeddings"])
    weights_a = lengths_a / lengths_a.sum()
    weights_b = lengths_b / lengths_b.sum()
    transport_cost = solve_transport(cost_matrix, weights_a, weights_b)
    similarity = max(0.0, 1.0 - transport_cost)
    return {
        "similarity": float(similarity),
        "transport_cost": float(transport_cost),
        "chunk_count_a": len(doc_a["chunks"]),
        "chunk_count_b": len(doc_b["chunks"]),
        "token_count_a": int(sum(lengths_a)),
        "token_count_b": int(sum(lengths_b)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--directory-name", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--chunk-token-budget", type=int, default=256)
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    SentenceTransformer = import_sentence_transformer()
    model = SentenceTransformer(args.embedding_model, device=args.device, trust_remote_code=True)
    tokenizer = model.tokenizer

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
                    "metric": "sentence_movers_similarity",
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
            doc_chunks = chunk_text_by_sentences(text, tokenizer, args.chunk_token_budget)
            docs.append(encode_document_chunks(model, doc_chunks))

        pair_scores = []
        for left, right in pair_indices(5):
            pair_scores.append(
                {
                    "sample_left": left,
                    "sample_right": right,
                    **document_pair_similarity(docs[left], docs[right]),
                }
            )

        similarity = mean([float(item["similarity"]) for item in pair_scores])
        chunk_counts = [len(doc["chunks"]) for doc in docs]
        token_counts = [sum(int(weight) for weight in doc["weights"]) for doc in docs]
        records.append(
            {
                "metric": "sentence_movers_similarity",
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
                    "embedding_model": args.embedding_model,
                    "chunk_token_budget": args.chunk_token_budget,
                    "device": args.device,
                    "cost": "cosine_distance_on_unit_normalized_chunk_embeddings",
                    "similarity_formula": "1 - transport_cost",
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
