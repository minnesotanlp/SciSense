#!/usr/bin/env python3
"""
Noisy T-SNE Dispersion Visualization

Loads precomputed t-SNE coordinates from embeddings.pkl and adds per-cluster
noise offsets whose magnitude scales linearly with paper_id rank. The result
illustrates how clusters become more dispersed as noise increases.
"""

import argparse
import pickle
from pathlib import Path
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt


# Configuration
MAX_NOISE = 5.0   # maximum noise offset in t-SNE coordinate units
NOISE_SEED = 42


def load_data(pkl_path: Path) -> tuple:
    """Load embeddings.pkl and return (tsne_coords, metadata)."""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data['tsne_coords'], data['metadata']


def apply_cluster_noise(
    tsne_coords: np.ndarray,
    metadata: List[Dict],
    max_noise: float = MAX_NOISE,
    seed: int = NOISE_SEED,
) -> np.ndarray:
    """
    Add per-cluster noise offsets to generation points only.

    For each doc_type ('infer', 'target'), paper_ids are sorted and assigned a
    linear noise scale:  rank 0 → 0.0,  rank N-1 → max_noise.
    A fixed random unit vector is drawn for each (paper_id, doc_type) cluster
    and scaled by the cluster's noise_scale; that single offset is added to
    every generation point in the cluster.  Ground-truth points are untouched.

    Returns a copy of tsne_coords with noise applied.
    """
    noisy_coords = tsne_coords.copy()
    rng = np.random.default_rng(seed)

    for doc_type in ('infer', 'target'):
        # Collect generation indices for this doc_type
        gen_indices = [
            i for i, m in enumerate(metadata)
            if m['file_type'] == 'generation' and m['doc_type'] == doc_type
        ]
        if not gen_indices:
            continue

        # Sorted unique paper_ids for this doc_type's generations
        paper_ids = sorted({metadata[i]['paper_id'] for i in gen_indices})
        n = len(paper_ids)

        for rank, paper_id in enumerate(paper_ids):
            # Linear scale: rank 0 → 0.0, rank N-1 → max_noise
            scale = (rank / (n - 1)) * max_noise if n > 1 else 0.0

            # Fixed random unit direction for this cluster
            raw = rng.standard_normal(2)
            unit_vec = raw / np.linalg.norm(raw)
            offset = scale * unit_vec

            # Apply offset to all generation points in this cluster
            cluster_indices = [
                i for i in gen_indices if metadata[i]['paper_id'] == paper_id
            ]
            for i in cluster_indices:
                noisy_coords[i] += offset

    return noisy_coords


def create_noisy_visualization(
    noisy_coords: np.ndarray,
    metadata: List[Dict],
    output_path: Path,
    original_coords: np.ndarray = None,
    max_noise: float = MAX_NOISE,
):
    """
    Create the noisy t-SNE visualization.

    Two side-by-side subplots, one per doc_type (infer, target).
    Generation points colored by per-cluster average distance to GT (plasma colormap).
    GT stars: white fill, black edge.
    Gray connecting lines from GT to each generation.
    """
    print("Creating noisy visualization...")

    coords_for_gt = original_coords if original_coords is not None else noisy_coords
    gt_indices = [i for i, m in enumerate(metadata) if m['file_type'] == 'ground_truth']
    gen_indices = [i for i, m in enumerate(metadata) if m['file_type'] == 'generation']
    gt_lookup = {(metadata[i]['paper_id'], metadata[i]['doc_type']): i for i in gt_indices}

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))

    for ax, doc_type in zip(axes, ('infer', 'target')):
        dt_gen = [i for i in gen_indices if metadata[i]['doc_type'] == doc_type]
        dt_gt  = [i for i in gt_indices  if metadata[i]['doc_type'] == doc_type]

        # Per-cluster average distance to GT
        paper_ids = sorted({metadata[i]['paper_id'] for i in dt_gen})
        cluster_avg_dist = {}
        for pid in paper_ids:
            cluster = [i for i in dt_gen if metadata[i]['paper_id'] == pid]
            key = (pid, doc_type)
            if key in gt_lookup:
                gt_pos = coords_for_gt[gt_lookup[key]]
                dists = np.linalg.norm(noisy_coords[cluster] - gt_pos, axis=1)
                cluster_avg_dist[pid] = dists.mean()
            else:
                cluster_avg_dist[pid] = 0.0

        color_vals = np.array([cluster_avg_dist[metadata[i]['paper_id']] for i in dt_gen])

        # Draw connecting lines
        for gen_idx in dt_gen:
            key = (metadata[gen_idx]['paper_id'], doc_type)
            if key in gt_lookup:
                gt_idx = gt_lookup[key]
                ax.plot(
                    [coords_for_gt[gt_idx, 0], noisy_coords[gen_idx, 0]],
                    [coords_for_gt[gt_idx, 1], noisy_coords[gen_idx, 1]],
                    color='gray', alpha=0.2, linewidth=0.5, zorder=1,
                )

        # Generation scatter (colored by avg dist)
        sc = ax.scatter(
            noisy_coords[dt_gen, 0], noisy_coords[dt_gen, 1],
            c=color_vals, cmap='plasma', marker='o', s=30,
            alpha=0.8, zorder=2, label='Generation',
        )

        # GT stars
        ax.scatter(
            coords_for_gt[dt_gt, 0], coords_for_gt[dt_gt, 1],
            c='white', marker='*', s=200, alpha=0.9, zorder=3,
            edgecolors='black', linewidths=0.8, label='Ground Truth',
        )

        fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02,
                     label='Avg distance to GT (t-SNE units)')
        ax.set_title(doc_type.capitalize(), fontsize=13)
        ax.set_xlabel('T-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('T-SNE Dimension 2', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Mechanically Varied Citation Distances', fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {output_path}")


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

    print(f"Loading data from {pkl_path}")
    tsne_coords, metadata = load_data(pkl_path)
    print(f"Loaded {len(metadata)} points")

    gt_count = sum(1 for m in metadata if m['file_type'] == 'ground_truth')
    gen_count = sum(1 for m in metadata if m['file_type'] == 'generation')
    print(f"  Ground-truth: {gt_count}  |  Generations: {gen_count}")

    print(f"Applying cluster noise (max_noise={MAX_NOISE}, seed={NOISE_SEED})")
    noisy_coords = apply_cluster_noise(tsne_coords, metadata, max_noise=MAX_NOISE, seed=NOISE_SEED)

    # Sanity check: ground-truth points must be unchanged
    gt_indices = [i for i, m in enumerate(metadata) if m['file_type'] == 'ground_truth']
    assert np.allclose(noisy_coords[gt_indices], tsne_coords[gt_indices]), \
        "Ground-truth points were unexpectedly modified!"
    print("Sanity check passed: ground-truth positions unchanged.")

    output_path = directory / "tsne_noisy.png"
    create_noisy_visualization(
        noisy_coords, metadata, output_path,
        original_coords=tsne_coords, max_noise=MAX_NOISE,
    )

    print("\n=== Summary ===")
    gen_indices = [i for i, m in enumerate(metadata) if m['file_type'] == 'generation']
    displacements = np.linalg.norm(noisy_coords[gen_indices] - tsne_coords[gen_indices], axis=1)
    print(f"Generation displacement  min={displacements.min():.3f}  "
          f"max={displacements.max():.3f}  mean={displacements.mean():.3f}")


if __name__ == "__main__":
    main()
