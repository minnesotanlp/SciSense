#!/usr/bin/env python3
"""
Text Embedding and T-SNE Visualization

Embeds text files using sentence-transformers, applies T-SNE dimensionality reduction,
and visualizes the results with connections between ground truth and generated files.
"""

import argparse
import re
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 384
STRIDE = 192
TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = 42
DISPLAY_CLUSTERS_PER_TYPE = 10
GENERATION_MARKER_SIZE = 120
GROUND_TRUTH_MARKER_SIZE = 420
AXIS_LABEL_FONT_SIZE = 20
TICK_LABEL_FONT_SIZE = 17
LEGEND_FONT_SIZE = 16


def parse_filename(filename: str) -> Optional[Dict]:
    """
    Parse filename to extract metadata.

    Returns dict with: file_type, paper_id, doc_type, sample_num (None for ground_truth)
    """
    # Match generation files: generation_<ID>_<TYPE>_sample<N>.txt
    gen_match = re.match(r'generation_(\d+)_(infer|target)_sample(\d+)\.txt', filename)
    if gen_match:
        return {
            'file_type': 'generation',
            'paper_id': int(gen_match.group(1)),
            'doc_type': gen_match.group(2),
            'sample_num': int(gen_match.group(3)),
            'filename': filename
        }

    # Match ground_truth files: ground_truth_<ID>_<TYPE>.txt
    gt_match = re.match(r'ground_truth_(\d+)_(infer|target)\.txt', filename)
    if gt_match:
        return {
            'file_type': 'ground_truth',
            'paper_id': int(gt_match.group(1)),
            'doc_type': gt_match.group(2),
            'sample_num': None,
            'filename': filename
        }

    return None


def chunk_text(text: str, model: SentenceTransformer, max_tokens: int = MAX_TOKENS, stride: int = STRIDE) -> List[str]:
    """
    Split text into overlapping chunks that fit within token limit.
    """
    # Tokenize the full text
    tokenizer = model.tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False)

    if len(tokens) <= max_tokens:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)

        if end >= len(tokens):
            break
        start += stride

    return chunks


def embed_text(text: str, model: SentenceTransformer) -> np.ndarray:
    """
    Embed text using chunking with mean pooling for long texts.
    """
    chunks = chunk_text(text, model)

    if len(chunks) == 1:
        return model.encode(chunks[0], show_progress_bar=False)

    # Embed all chunks and mean pool
    chunk_embeddings = model.encode(chunks, show_progress_bar=False)
    return np.mean(chunk_embeddings, axis=0)


def load_and_embed_files(directory: Path, model: SentenceTransformer) -> Tuple[np.ndarray, List[Dict]]:
    """
    Load all text files and compute embeddings.

    Returns:
        embeddings: numpy array of shape (n_files, embedding_dim)
        metadata: list of dicts with file metadata
    """
    embeddings = []
    metadata = []

    # Find all relevant files
    files = sorted(directory.glob("*.txt"))
    relevant_files = []

    for f in files:
        parsed = parse_filename(f.name)
        if parsed:
            relevant_files.append((f, parsed))

    print(f"Found {len(relevant_files)} files to process")

    for filepath, meta in tqdm(relevant_files, desc="Embedding files"):
        # Read file content
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()

        # Compute embedding
        embedding = embed_text(text, model)
        embeddings.append(embedding)
        metadata.append(meta)

    return np.array(embeddings), metadata


def apply_tsne(embeddings: np.ndarray) -> np.ndarray:
    """
    Apply T-SNE dimensionality reduction.
    """
    print("Applying T-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        random_state=TSNE_RANDOM_STATE,
        max_iter=1000,
        verbose=1
    )
    return tsne.fit_transform(embeddings)


def select_display_paper_ids(metadata: List[Dict], doc_type: str, n_clusters: int = DISPLAY_CLUSTERS_PER_TYPE) -> set[int]:
    """
    Select a deterministic subset of paper_id clusters to display for one doc_type.
    """
    paper_ids = sorted({m['paper_id'] for m in metadata if m['doc_type'] == doc_type})
    if len(paper_ids) <= n_clusters:
        return set(paper_ids)

    positions = np.linspace(0, len(paper_ids) - 1, num=n_clusters)
    selected = {paper_ids[int(round(position))] for position in positions}

    # Rounding can theoretically collapse adjacent points, so backfill deterministically.
    if len(selected) < n_clusters:
        for paper_id in paper_ids:
            selected.add(paper_id)
            if len(selected) == n_clusters:
                break

    return selected


def load_cached_raw_embeddings(raw_pkl_path: Path) -> Optional[Tuple[np.ndarray, List[Dict]]]:
    """
    Load cached raw embeddings only when the cache provenance matches the current config.
    """
    if not raw_pkl_path.exists():
        return None

    print(f"Loading cached embeddings from {raw_pkl_path}")
    with open(raw_pkl_path, 'rb') as f:
        cached = pickle.load(f)

    if not isinstance(cached, dict):
        print("Cached raw embeddings are not in the expected format; recomputing.")
        return None

    required_keys = {'embeddings', 'metadata', 'embedding_model', 'max_tokens', 'stride'}
    if not required_keys.issubset(cached):
        print("Cached raw embeddings are missing provenance metadata; recomputing.")
        return None

    if cached['embedding_model'] != MODEL_NAME:
        print(
            f"Cached raw embeddings use {cached['embedding_model']} instead of {MODEL_NAME}; recomputing."
        )
        return None

    if cached['max_tokens'] != MAX_TOKENS or cached['stride'] != STRIDE:
        print("Cached raw embeddings use different chunking settings; recomputing.")
        return None

    embeddings = cached['embeddings']
    metadata = cached['metadata']
    print(f"Loaded {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
    return embeddings, metadata


def create_visualization(tsne_coords: np.ndarray, metadata: List[Dict], output_path: Path):
    """
    Create T-SNE visualization with connections between ground truth and generations.
    """
    print("Creating visualization...")

    fig, ax = plt.subplots(figsize=(14, 10))

    displayed_paper_ids = {
        doc_type: select_display_paper_ids(metadata, doc_type)
        for doc_type in ('infer', 'target')
    }

    def is_displayed(meta: Dict) -> bool:
        return meta['paper_id'] in displayed_paper_ids[meta['doc_type']]

    # Separate ground truth and generation points
    gt_indices = [
        i for i, m in enumerate(metadata)
        if m['file_type'] == 'ground_truth' and is_displayed(m)
    ]
    gen_indices = [
        i for i, m in enumerate(metadata)
        if m['file_type'] == 'generation' and is_displayed(m)
    ]

    # Create lookup for ground truth by (paper_id, doc_type)
    gt_lookup = {}
    for i in gt_indices:
        key = (metadata[i]['paper_id'], metadata[i]['doc_type'])
        gt_lookup[key] = i

    # Draw connections first (so they're behind points)
    for gen_idx in gen_indices:
        meta = metadata[gen_idx]
        key = (meta['paper_id'], meta['doc_type'])
        if key in gt_lookup:
            gt_idx = gt_lookup[key]
            # Draw line from ground truth to generation
            ax.plot(
                [tsne_coords[gt_idx, 0], tsne_coords[gen_idx, 0]],
                [tsne_coords[gt_idx, 1], tsne_coords[gen_idx, 1]],
                color='gray', alpha=0.2, linewidth=0.5, zorder=1
            )

    # Plot generation points (circles)
    for doc_type, color in [('infer', 'blue'), ('target', 'red')]:
        indices = [i for i in gen_indices if metadata[i]['doc_type'] == doc_type]
        if indices:
            ax.scatter(
                tsne_coords[indices, 0],
                tsne_coords[indices, 1],
                c=color, marker='o', s=GENERATION_MARKER_SIZE, alpha=0.6, zorder=2,
                label=f'Generation ({doc_type})'
            )

    # Plot ground truth points (stars, larger)
    for doc_type, color in [('infer', 'blue'), ('target', 'red')]:
        indices = [i for i in gt_indices if metadata[i]['doc_type'] == doc_type]
        if indices:
            ax.scatter(
                tsne_coords[indices, 0],
                tsne_coords[indices, 1],
                c=color, marker='*', s=GROUND_TRUTH_MARKER_SIZE, alpha=0.9, zorder=3,
                edgecolors='black', linewidths=0.5,
                label=f'Ground Truth ({doc_type})'
            )

    ax.set_xlabel('T-SNE Dimension 1', fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel('T-SNE Dimension 2', fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    ax.legend(loc='best', fontsize=LEGEND_FONT_SIZE)
    ax.grid(True, alpha=0.3)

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
    raw_pkl_path = directory / "embeddings_raw.pkl"

    # Load cached raw embeddings if available, otherwise compute them
    cached_embeddings = load_cached_raw_embeddings(raw_pkl_path)
    if cached_embeddings is not None:
        embeddings, metadata = cached_embeddings
    else:
        # Load model
        print(f"Loading model: {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME)

        # Load and embed files
        embeddings, metadata = load_and_embed_files(directory, model)
        print(f"Computed {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")

        # Save raw embeddings immediately (before T-SNE)
        with open(raw_pkl_path, 'wb') as f:
            pickle.dump({
                'embeddings': embeddings,
                'metadata': metadata,
                'embedding_model': MODEL_NAME,
                'max_tokens': MAX_TOKENS,
                'stride': STRIDE,
            }, f)
        print(f"Saved raw embeddings to {raw_pkl_path}")

    # Apply T-SNE
    tsne_coords = apply_tsne(embeddings)

    # Save complete data (embeddings + T-SNE coords)
    pkl_path = directory / "embeddings.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'embeddings': embeddings,
            'metadata': metadata,
            'tsne_coords': tsne_coords,
            'embedding_model': MODEL_NAME,
            'max_tokens': MAX_TOKENS,
            'stride': STRIDE,
        }, f)
    print(f"Saved complete data to {pkl_path}")

    # Save numpy arrays
    npz_path = directory / "embeddings.npz"
    np.savez(
        npz_path,
        embeddings=embeddings,
        tsne_coords=tsne_coords,
        paper_ids=np.array([m['paper_id'] for m in metadata]),
        doc_types=np.array([m['doc_type'] for m in metadata]),
        file_types=np.array([m['file_type'] for m in metadata]),
        sample_nums=np.array([m['sample_num'] if m['sample_num'] is not None else -1 for m in metadata]),
        filenames=np.array([m['filename'] for m in metadata]),
    )
    print(f"Saved numpy arrays to {npz_path}")

    # Create visualization
    viz_path = directory / "tsne_visualization.png"
    create_visualization(tsne_coords, metadata, viz_path)

    # Summary
    print("\n=== Summary ===")
    print(f"Total files processed: {len(metadata)}")
    print(f"Ground truth files: {sum(1 for m in metadata if m['file_type'] == 'ground_truth')}")
    print(f"Generation files: {sum(1 for m in metadata if m['file_type'] == 'generation')}")
    print(f"Infer type: {sum(1 for m in metadata if m['doc_type'] == 'infer')}")
    print(f"Target type: {sum(1 for m in metadata if m['doc_type'] == 'target')}")


if __name__ == "__main__":
    main()
