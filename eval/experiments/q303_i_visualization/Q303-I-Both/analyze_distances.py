#!/usr/bin/env python3
"""
Distance Analysis of Generation Embeddings

Gen → Ground Truth Distance: Cosine distance from each generation to its corresponding ground truth.
Within-Group Pairwise Distance: Pairwise cosine distance between all generations sharing the same ground truth.

Both metrics are computed and reported separately for 'infer' and 'target' doc types.
"""

import argparse
import pickle
from pathlib import Path
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_distances


def load_data(pkl_path: Path) -> tuple:
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data['embeddings'], data['metadata']


def unit_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-10, None)


def compute_gen_to_gt_distances(embeddings: np.ndarray, metadata: list) -> dict:
    """
    Gen → Ground Truth Distance: cosine distance from each generation to its corresponding ground truth.
    Returns {'infer': [distances], 'target': [distances]}.
    """
    emb = unit_normalize(embeddings)

    # Build ground-truth lookup: (paper_id, doc_type) -> index
    gt_lookup = {}
    for i, m in enumerate(metadata):
        if m['file_type'] == 'ground_truth':
            gt_lookup[(m['paper_id'], m['doc_type'])] = i

    results = {'infer': [], 'target': []}
    for i, m in enumerate(metadata):
        if m['file_type'] != 'generation':
            continue
        key = (m['paper_id'], m['doc_type'])
        if key not in gt_lookup:
            continue
        gt_idx = gt_lookup[key]
        dist = float(cosine_distances(emb[[i]], emb[[gt_idx]])[0, 0])
        results[m['doc_type']].append(dist)

    return results


def compute_within_group_distances(embeddings: np.ndarray, metadata: list) -> dict:
    """
    Within-Group Pairwise Distance: pairwise cosine distances between all generations sharing the same
    ground truth (same paper_id + doc_type).
    Returns {'infer': [distances], 'target': [distances]}.
    """
    emb = unit_normalize(embeddings)

    # Group generation indices by (paper_id, doc_type)
    groups: dict = {}
    for i, m in enumerate(metadata):
        if m['file_type'] != 'generation':
            continue
        key = (m['paper_id'], m['doc_type'])
        groups.setdefault(key, []).append(i)

    results = {'infer': [], 'target': []}
    for (paper_id, doc_type), indices in groups.items():
        if len(indices) < 2:
            continue
        group_emb = emb[indices]
        dists = cosine_distances(group_emb)
        # Take upper triangle (excluding diagonal)
        upper = dists[np.triu_indices(len(indices), k=1)]
        results[doc_type].extend(upper.tolist())

    return results


def print_summary(label: str, distances: dict):
    print(f"\n=== {label} ===")
    for doc_type in ('infer', 'target'):
        d = distances[doc_type]
        if d:
            arr = np.array(d)
            print(f"  {doc_type:6s}  n={len(arr):4d}  mean={arr.mean():.4f}  "
                  f"std={arr.std():.4f}  min={arr.min():.4f}  max={arr.max():.4f}")
        else:
            print(f"  {doc_type:6s}  no data")


def plot_distributions(gen_to_gt: dict, within_group: dict, output_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex='all', sharey='all')
    fig.suptitle('Generation Embedding Distance Distributions', fontsize=15)

    configs = [
        (0, 0, gen_to_gt,    'infer',  'Gen → Ground Truth Distance (infer)'),
        (0, 1, within_group, 'infer',  'Within-Group Pairwise Distance (infer)'),
        (1, 0, gen_to_gt,    'target', 'Gen → Ground Truth Distance (target)'),
        (1, 1, within_group, 'target', 'Within-Group Pairwise Distance (target)'),
    ]

    for row, col, data, doc_type, title in configs:
        ax = axes[row, col]
        d = np.array(data[doc_type])
        if len(d) == 0:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=11)
            continue

        color = 'steelblue' if doc_type == 'infer' else 'tomato'
        ax.hist(d, bins=30, color=color, alpha=0.75, edgecolor='white')
        ax.axvline(d.mean(), color='black', linewidth=1.5, linestyle='--',
                   label=f'mean = {d.mean():.4f}')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Cosine Distance', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved plot to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/Q303-I-Both"),
    )
    args = parser.parse_args()

    directory = args.input_dir
    pkl_path = directory / "embeddings.pkl"

    print(f"Loading embeddings from {pkl_path}")
    embeddings, metadata = load_data(pkl_path)
    print(f"Loaded {len(embeddings)} embeddings (dim={embeddings.shape[1]})")

    gen_to_gt = compute_gen_to_gt_distances(embeddings, metadata)
    within_group = compute_within_group_distances(embeddings, metadata)

    print_summary("Gen → Ground Truth Distance", gen_to_gt)
    print_summary("Within-Group Pairwise Distance", within_group)

    plot_path = directory / "distance_distributions.png"
    plot_distributions(gen_to_gt, within_group, plot_path)


if __name__ == "__main__":
    main()
