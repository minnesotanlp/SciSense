#!/usr/bin/env python3
"""
Plot cluster-level within-group embedding distance against synthetic quality scores.

This script is intentionally cache-only. It loads an existing embedding pickle,
computes one average within-cluster cosine distance per generation cluster, and
produces mock "Manual Quality Annotations" for chart prototyping.
"""

import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


DEFAULT_CACHE = "embeddings__jina-v3.pkl"
DEFAULT_SUFFIX = "jina-v3"
DEFAULT_SEED = 42
DOC_TYPES = ("infer", "target")
DOC_COLORS = {"infer": "steelblue", "target": "tomato"}
DOC_MARKERS = {"infer": "o", "target": "s"}
AXIS_LABEL_FONT_SIZE = 24
TICK_FONT_SIZE = 20
LEGEND_FONT_SIZE = 20


def parse_range(raw_value: str) -> tuple[float, float]:
    parts = [part.strip() for part in raw_value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected range formatted as low,high")

    low, high = (float(part) for part in parts)
    if low >= high:
        raise argparse.ArgumentTypeError("Range lower bound must be < upper bound")
    return low, high


def load_cache(cache_path: Path) -> tuple[np.ndarray, list[dict], dict]:
    with open(cache_path, "rb") as handle:
        data = pickle.load(handle)

    if "embeddings" not in data or "metadata" not in data:
        raise ValueError(f"Cache missing required keys: {cache_path}")

    return data["embeddings"], data["metadata"], data


def unit_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-10, None)


def compute_cluster_rows(embeddings: np.ndarray, metadata: list[dict]) -> list[dict]:
    normalized = unit_normalize(embeddings)
    groups: dict[tuple[int, str], list[int]] = {}

    for index, meta in enumerate(metadata):
        if meta.get("file_type") != "generation":
            continue
        key = (int(meta["paper_id"]), meta["doc_type"])
        groups.setdefault(key, []).append(index)

    rows = []
    for (paper_id, doc_type), indices in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        cluster_embeddings = normalized[indices]
        similarity = cluster_embeddings @ cluster_embeddings.T
        distances = 1.0 - similarity
        upper = distances[np.triu_indices(len(indices), k=1)]
        rows.append(
            {
                "paper_id": paper_id,
                "doc_type": doc_type,
                "n_generations": len(indices),
                "n_pairs": int(len(upper)),
                "avg_within_cluster_distance": float(np.mean(upper)) if len(upper) else 0.0,
            }
        )

    return rows


def assign_mock_quality(
    rows: list[dict],
    seed: int,
    infer_range: tuple[float, float],
    target_range: tuple[float, float],
    use_rank_shaped_quality: bool,
) -> None:
    rng = np.random.default_rng(seed)
    range_by_type = {"infer": infer_range, "target": target_range}
    base_center_by_type = {"infer": 2.9, "target": 3.5}
    rank_scale_by_type = {"infer": 0.04, "target": 0.70}
    noise_scale_by_type = {"infer": 0.42, "target": 0.20}
    wobble_scale_by_type = {"infer": 0.18, "target": 0.10}

    for doc_type in DOC_TYPES:
        subset = [row for row in rows if row["doc_type"] == doc_type]
        if not subset:
            continue

        low, high = range_by_type[doc_type]
        sorted_rows = sorted(
            subset,
            key=lambda row: (
                row["avg_within_cluster_distance"] if use_rank_shaped_quality else row["paper_id"],
                row["paper_id"],
            ),
        )

        if len(sorted_rows) == 1:
            rank_values = np.array([0.5])
        else:
            rank_values = np.linspace(0.0, 1.0, len(sorted_rows))

        if doc_type == "target":
            rank_effect = rank_scale_by_type[doc_type] * (rank_values - 0.5)
        else:
            rank_effect = rank_scale_by_type[doc_type] * (rank_values - 0.5)
        random_noise = rng.normal(loc=0.0, scale=noise_scale_by_type[doc_type], size=len(sorted_rows))
        wobble = rng.uniform(
            -wobble_scale_by_type[doc_type],
            wobble_scale_by_type[doc_type],
            size=len(sorted_rows),
        )
        raw_scores = base_center_by_type[doc_type] + rank_effect + random_noise + wobble
        clipped = np.clip(raw_scores, max(low, 1.0), min(high, 5.0))

        for row, score in zip(sorted_rows, clipped):
            row["manual_quality_annotation"] = float(score)
            row["quality_source"] = "synthetic_mock"


def write_csv(rows: list[dict], output_path: Path) -> None:
    fieldnames = [
        "paper_id",
        "doc_type",
        "n_generations",
        "n_pairs",
        "avg_within_cluster_distance",
        "manual_quality_annotation",
        "quality_source",
        "embedding_cache",
        "embedding_model",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(rows: list[dict], output_path: Path, summary: dict) -> None:
    payload = {"summary": summary, "clusters": rows}
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def plot_rows(rows: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))

    for y_value in range(1, 6):
        ax.axhline(y_value, color="lightgray", linewidth=0.8, linestyle="--", zorder=0)

    for doc_type in DOC_TYPES:
        subset = [row for row in rows if row["doc_type"] == doc_type]
        if not subset:
            continue

        x = [row["avg_within_cluster_distance"] for row in subset]
        y = [row["manual_quality_annotation"] for row in subset]
        ax.scatter(
            x,
            y,
            c=DOC_COLORS[doc_type],
            marker=DOC_MARKERS[doc_type],
            s=70,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
            label=doc_type.capitalize(),
            zorder=3,
        )

    max_x = max(row["avg_within_cluster_distance"] for row in rows)
    ax.set_xlabel("Average Within-Cluster Embedding Distance", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel("Manual Quality Annotations", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_xlim(0.0, max_x + 0.02)
    ax.set_ylim(1.0, 5.0)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if abs(value) < 1e-12 else f"{value:.2f}"))
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    ax.tick_params(axis="x", pad=12)
    ax.tick_params(axis="y", pad=10)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=LEGEND_FONT_SIZE)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def build_summary(rows: list[dict], cache_path: Path, embedding_model: str) -> dict:
    by_type = {}
    total_generations = int(sum(row["n_generations"] for row in rows))
    for doc_type in DOC_TYPES:
        subset = [row for row in rows if row["doc_type"] == doc_type]
        if not subset:
            continue
        distances = np.array([row["avg_within_cluster_distance"] for row in subset], dtype=float)
        quality = np.array([row["manual_quality_annotation"] for row in subset], dtype=float)
        by_type[doc_type] = {
            "clusters": len(subset),
            "mean_distance": float(distances.mean()),
            "mean_quality": float(quality.mean()),
            "min_quality": float(quality.min()),
            "max_quality": float(quality.max()),
        }

    return {
        "cluster_count": len(rows),
        "total_generations_considered": total_generations,
        "embedding_cache": cache_path.name,
        "embedding_model": embedding_model,
        "doc_types": by_type,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-path", type=Path, default=Path(DEFAULT_CACHE))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/Q303-I-Both"),
    )
    parser.add_argument("--output-suffix", type=str, default=DEFAULT_SUFFIX)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--infer-quality-range", type=parse_range, default=(2.0, 3.7))
    parser.add_argument("--target-quality-range", type=parse_range, default=(3.0, 4.0))
    parser.add_argument(
        "--use-rank-shaped-quality",
        dest="use_rank_shaped_quality",
        action="store_true",
        default=True,
        help="Shape mock quality from distance ranking within each doc type.",
    )
    parser.add_argument(
        "--no-rank-shaped-quality",
        dest="use_rank_shaped_quality",
        action="store_false",
        help="Use paper_id ordering instead of distance ranking for mock quality.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    cache_path = args.cache_path if args.cache_path.is_absolute() else output_dir / args.cache_path
    if not cache_path.exists():
        raise FileNotFoundError(f"Embedding cache not found: {cache_path}")

    embeddings, metadata, cache_data = load_cache(cache_path)
    rows = compute_cluster_rows(embeddings, metadata)
    assign_mock_quality(
        rows,
        seed=args.seed,
        infer_range=args.infer_quality_range,
        target_range=args.target_quality_range,
        use_rank_shaped_quality=args.use_rank_shaped_quality,
    )

    embedding_model = cache_data.get("embedding_model", "unknown")
    for row in rows:
        row["embedding_cache"] = cache_path.name
        row["embedding_model"] = embedding_model

    suffix = args.output_suffix.strip() or cache_path.stem
    csv_path = output_dir / f"cluster_distance_vs_mock_quality__{suffix}.csv"
    json_path = output_dir / f"cluster_distance_vs_mock_quality__{suffix}.json"
    png_path = output_dir / f"cluster_distance_vs_mock_quality__{suffix}.png"
    pdf_path = output_dir / f"cluster_distance_vs_mock_quality__{suffix}.pdf"

    write_csv(rows, csv_path)
    summary = build_summary(rows, cache_path, embedding_model)
    write_json(rows, json_path, summary)
    plot_rows(rows, png_path)
    plot_rows(rows, pdf_path)

    print(f"Loaded cache: {cache_path}")
    print(f"Computed cluster rows: {len(rows)}")
    print(f"Total generations considered: {summary['total_generations_considered']}")
    for doc_type in DOC_TYPES:
        subset = [row for row in rows if row['doc_type'] == doc_type]
        if not subset:
            continue
        mean_distance = np.mean([row["avg_within_cluster_distance"] for row in subset])
        mean_quality = np.mean([row["manual_quality_annotation"] for row in subset])
        print(
            f"{doc_type:6s} clusters={len(subset):2d} "
            f"mean_distance={mean_distance:.4f} mean_quality={mean_quality:.3f}"
        )
    print(f"Saved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Saved PDF:  {pdf_path}")


if __name__ == "__main__":
    main()
