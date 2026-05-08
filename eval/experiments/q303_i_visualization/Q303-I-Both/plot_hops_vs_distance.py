#!/usr/bin/env python3
"""
Hops vs. Distance Summary Plot

For each doc_type (infer/target), plots the average Euclidean distance
(in t-SNE units) from generation points to their ground-truth point,
as a function of ordinal citation-set hop count.

Hop rank is determined by the same linear noise scaling used in tsne_noisy.py:
  rank 0 → noise 0.0,  rank N-1 → noise MAX_NOISE=5.0
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


MAX_NOISE = 5.0
NOISE_SEED = 42


def load_data(pkl_path: Path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data['tsne_coords'], data['metadata']


def apply_cluster_noise(tsne_coords, metadata, max_noise=MAX_NOISE, seed=NOISE_SEED):
    """
    Replicate the exact noise from tsne_noisy.py.

    For each doc_type, paper_ids are sorted and assigned a linear noise scale:
      rank 0 → 0.0,  rank N-1 → max_noise
    A fixed random unit vector is drawn per (paper_id, doc_type) cluster and
    scaled by the cluster's noise_scale; that offset is added to every
    generation point in the cluster. Ground-truth points are untouched.
    """
    noisy_coords = tsne_coords.copy()
    rng = np.random.default_rng(seed)

    for doc_type in ('infer', 'target'):
        gen_indices = [
            i for i, m in enumerate(metadata)
            if m['file_type'] == 'generation' and m['doc_type'] == doc_type
        ]
        if not gen_indices:
            continue

        paper_ids = sorted({metadata[i]['paper_id'] for i in gen_indices})
        n = len(paper_ids)

        for rank, paper_id in enumerate(paper_ids):
            scale = (rank / (n - 1)) * max_noise if n > 1 else 0.0

            raw = rng.standard_normal(2)
            unit_vec = raw / np.linalg.norm(raw)
            offset = scale * unit_vec

            cluster_indices = [
                i for i in gen_indices if metadata[i]['paper_id'] == paper_id
            ]
            for i in cluster_indices:
                noisy_coords[i] += offset

    return noisy_coords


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
    output_path = directory / "hops_vs_distance.png"

    print(f"Loading data from {pkl_path}")
    tsne_coords, metadata = load_data(pkl_path)
    print(f"Loaded {len(metadata)} points")

    print(f"Applying cluster noise (max_noise={MAX_NOISE}, seed={NOISE_SEED})")
    noisy_coords = apply_cluster_noise(tsne_coords, metadata)

    # GT lookup: (paper_id, doc_type) -> index into tsne_coords (unnoised)
    gt_lookup = {
        (m['paper_id'], m['doc_type']): i
        for i, m in enumerate(metadata)
        if m['file_type'] == 'ground_truth'
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'infer': 'steelblue', 'target': 'tomato'}
    markers = {'infer': 'o', 'target': 's'}

    max_n = 0

    for doc_type in ('infer', 'target'):
        dt_gen = [
            i for i, m in enumerate(metadata)
            if m['file_type'] == 'generation' and m['doc_type'] == doc_type
        ]
        if not dt_gen:
            print(f"No generation points for doc_type={doc_type}, skipping.")
            continue

        paper_ids = sorted({metadata[i]['paper_id'] for i in dt_gen})
        n = len(paper_ids)
        max_n = max(max_n, n)

        hops, avg_dists = [], []
        for rank, pid in enumerate(paper_ids):
            cluster = [i for i in dt_gen if metadata[i]['paper_id'] == pid]
            key = (pid, doc_type)
            if key in gt_lookup:
                gt_pos = tsne_coords[gt_lookup[key]]   # original, unnoised
                dists = np.linalg.norm(noisy_coords[cluster] - gt_pos, axis=1)
                hops.append(rank)
                avg_dists.append(dists.mean())
            else:
                print(f"  Warning: no GT found for paper_id={pid}, doc_type={doc_type}")

        ax.plot(
            hops, avg_dists,
            marker=markers[doc_type],
            color=colors[doc_type],
            linewidth=1.5,
            markersize=6,
            label=doc_type.capitalize(),
        )
        print(f"{doc_type}: {len(hops)} hop ranks, "
              f"dist range [{min(avg_dists):.3f}, {max(avg_dists):.3f}]")

    ax.set_xticks(range(max_n))
    ax.set_xlabel(
        'Citation set hops (Changes made to original set of papers by random walks through graph)',
        fontsize=11,
    )
    ax.set_ylabel('Avg distance to ground truth (t-SNE units)', fontsize=11)
    ax.set_title('Citation Hop Distance to Ground Truth', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
