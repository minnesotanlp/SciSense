#!/usr/bin/env python3
"""
Generate combined plots for all Q303-I variants.

Outputs (in this directory):
1) Q303-I-models_tsne_visualization_combined.png
   - 2x2 grid (Both, None, Infer, Target)
   - Each panel mirrors tsne_visualization style
   - Uses only 10 infer + 10 target GT IDs (plus all their generations)
   - Annotates infer/target pairing by rank with a compact pair table

2) distance_combined.png
   - 2x4 grid (rows: infer/target, columns: model)
   - Only "Within-Group Pairwise Distance" histograms
"""

import pickle
import re
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm


MODEL_DIRS = ["Q303-I-Both", "Q303-I-None", "Q303-I-Infer", "Q303-I-Target"]

# Long-context embedding model (8192 tokens).
SENTENCE_MODEL = "BAAI/bge-m3"
MAX_TOKENS = 7500
STRIDE = 3750
TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = 42
N_GT_PER_DOC_TYPE = 10


def model_tag(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-").lower()


def parse_filename(filename: str) -> Optional[Dict]:
    gen_match = re.match(r"generation_(\d+)_(infer|target)_sample(\d+)\.txt", filename)
    if gen_match:
        return {
            "file_type": "generation",
            "paper_id": int(gen_match.group(1)),
            "doc_type": gen_match.group(2),
            "sample_num": int(gen_match.group(3)),
            "filename": filename,
        }

    gt_match = re.match(r"ground_truth_(\d+)_(infer|target)\.txt", filename)
    if gt_match:
        return {
            "file_type": "ground_truth",
            "paper_id": int(gt_match.group(1)),
            "doc_type": gt_match.group(2),
            "sample_num": None,
            "filename": filename,
        }

    return None


def chunk_text(text: str, model: SentenceTransformer, max_tokens: int, stride: int) -> List[str]:
    tokenizer = model.tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(tokenizer.decode(chunk_tokens, skip_special_tokens=True))
        if end >= len(tokens):
            break
        start += stride
    return chunks


def embed_text(text: str, model: SentenceTransformer, max_tokens: int, stride: int) -> np.ndarray:
    chunks = chunk_text(text, model, max_tokens=max_tokens, stride=stride)
    if len(chunks) == 1:
        return model.encode(chunks[0], show_progress_bar=False)
    chunk_embeddings = model.encode(chunks, show_progress_bar=False)
    return np.mean(chunk_embeddings, axis=0)


def compute_embeddings_for_directory(
    directory: Path, model: SentenceTransformer, max_tokens: int, stride: int
) -> Tuple[np.ndarray, List[Dict], np.ndarray]:
    files = sorted(directory.glob("*.txt"))
    relevant = []
    for f in files:
        parsed = parse_filename(f.name)
        if parsed:
            relevant.append((f, parsed))

    embeddings = []
    metadata = []
    for filepath, meta in tqdm(relevant, desc=f"Embedding {directory.name}"):
        text = filepath.read_text(encoding="utf-8")
        embeddings.append(embed_text(text, model, max_tokens=max_tokens, stride=stride))
        metadata.append(meta)

    embeddings_np = np.array(embeddings)
    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        random_state=TSNE_RANDOM_STATE,
        max_iter=1000,
        verbose=0,
    )
    tsne_coords = tsne.fit_transform(embeddings_np)
    return embeddings_np, metadata, tsne_coords


def cache_matches_model(data: Dict, model_name: str, max_tokens: int, stride: int) -> bool:
    return (
        data.get("embedding_model") == model_name
        and data.get("max_tokens") == max_tokens
        and data.get("stride") == stride
    )


def load_or_create_embeddings(
    directory: Path,
    model: Optional[SentenceTransformer],
    model_name: str,
    max_tokens: int,
    stride: int,
    force_recompute: bool,
    cache_tag: str,
) -> Tuple[np.ndarray, List[Dict], np.ndarray]:
    pkl_path = directory / f"embeddings__{cache_tag}.pkl"
    npz_path = directory / f"embeddings__{cache_tag}.npz"

    if pkl_path.exists() and not force_recompute:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        if cache_matches_model(data, model_name=model_name, max_tokens=max_tokens, stride=stride):
            return data["embeddings"], data["metadata"], data["tsne_coords"]

    if model is None:
        raise RuntimeError(f"Missing embeddings for {directory} and no embedding model loaded.")

    embeddings, metadata, tsne_coords = compute_embeddings_for_directory(
        directory, model, max_tokens=max_tokens, stride=stride
    )

    with open(pkl_path, "wb") as f:
        pickle.dump(
            {
                "embeddings": embeddings,
                "metadata": metadata,
                "tsne_coords": tsne_coords,
                "embedding_model": model_name,
                "max_tokens": max_tokens,
                "stride": stride,
            },
            f,
        )
    np.savez(
        npz_path,
        embeddings=embeddings,
        tsne_coords=tsne_coords,
        paper_ids=np.array([m["paper_id"] for m in metadata]),
        doc_types=np.array([m["doc_type"] for m in metadata]),
        file_types=np.array([m["file_type"] for m in metadata]),
        sample_nums=np.array([m["sample_num"] if m["sample_num"] is not None else -1 for m in metadata]),
        filenames=np.array([m["filename"] for m in metadata]),
        embedding_model=np.array([model_name]),
        max_tokens=np.array([max_tokens]),
        stride=np.array([stride]),
    )
    return embeddings, metadata, tsne_coords


def select_subset_ids(metadata: List[Dict]) -> Tuple[List[int], List[int]]:
    infer_ids = sorted({m["paper_id"] for m in metadata if m["file_type"] == "ground_truth" and m["doc_type"] == "infer"})[:N_GT_PER_DOC_TYPE]
    target_ids = sorted({m["paper_id"] for m in metadata if m["file_type"] == "ground_truth" and m["doc_type"] == "target"})[:N_GT_PER_DOC_TYPE]
    return infer_ids, target_ids


def plot_tsne_combined(model_payloads: Dict[str, Tuple[np.ndarray, List[Dict], np.ndarray]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(22, 18))
    # Row-major layout requested:
    # upper-left None, upper-right Both, lower-left Target, lower-right Infer
    panel_order = ["Q303-I-None", "Q303-I-Both", "Q303-I-Target", "Q303-I-Infer"]
    short_title = {
        "Q303-I-None": "None",
        "Q303-I-Both": "Both",
        "Q303-I-Infer": "Infer",
        "Q303-I-Target": "Target",
    }

    for ax, model_name in zip(axes.flatten(), panel_order):
        _, metadata, tsne_coords = model_payloads[model_name]

        infer_ids, target_ids = select_subset_ids(metadata)
        selected = {
            ("infer", pid) for pid in infer_ids
        } | {
            ("target", pid) for pid in target_ids
        }

        subset_indices = [
            i for i, m in enumerate(metadata)
            if (m["doc_type"], m["paper_id"]) in selected and m["file_type"] in {"generation", "ground_truth"}
        ]
        gt_indices = [i for i in subset_indices if metadata[i]["file_type"] == "ground_truth"]
        gen_indices = [i for i in subset_indices if metadata[i]["file_type"] == "generation"]

        gt_lookup = {(metadata[i]["paper_id"], metadata[i]["doc_type"]): i for i in gt_indices}

        for gen_idx in gen_indices:
            key = (metadata[gen_idx]["paper_id"], metadata[gen_idx]["doc_type"])
            gt_idx = gt_lookup.get(key)
            if gt_idx is None:
                continue
            ax.plot(
                [tsne_coords[gt_idx, 0], tsne_coords[gen_idx, 0]],
                [tsne_coords[gt_idx, 1], tsne_coords[gen_idx, 1]],
                color="gray",
                alpha=0.22,
                linewidth=0.6,
                zorder=1,
            )

        colors = {"infer": "royalblue", "target": "tomato"}
        for doc_type in ("infer", "target"):
            doc_gen = [i for i in gen_indices if metadata[i]["doc_type"] == doc_type]
            doc_gt = [i for i in gt_indices if metadata[i]["doc_type"] == doc_type]
            if doc_gen:
                ax.scatter(
                    tsne_coords[doc_gen, 0],
                    tsne_coords[doc_gen, 1],
                    c=colors[doc_type],
                    marker="o",
                    s=26,
                    alpha=0.62,
                    zorder=2,
                    label=f"Generation ({doc_type})",
                )
            if doc_gt:
                ax.scatter(
                    tsne_coords[doc_gt, 0],
                    tsne_coords[doc_gt, 1],
                    c=colors[doc_type],
                    marker="*",
                    s=170,
                    alpha=0.95,
                    zorder=3,
                    edgecolors="black",
                    linewidths=0.6,
                    label=f"Ground Truth ({doc_type})",
                )

        for idx, (infer_id, target_id) in enumerate(zip(infer_ids, target_ids), start=1):
            infer_gt = gt_lookup.get((infer_id, "infer"))
            target_gt = gt_lookup.get((target_id, "target"))
            if infer_gt is not None:
                ax.annotate(
                    f"P{idx}",
                    (tsne_coords[infer_gt, 0], tsne_coords[infer_gt, 1]),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=12,
                    color="navy",
                    zorder=4,
                )
            if target_gt is not None:
                ax.annotate(
                    f"P{idx}",
                    (tsne_coords[target_gt, 0], tsne_coords[target_gt, 1]),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=12,
                    color="darkred",
                    zorder=4,
                )

        ax.set_title(short_title[model_name], fontsize=20)
        ax.set_xlabel("t-SNE 1", fontsize=16)
        ax.set_ylabel("t-SNE 2", fontsize=16)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def unit_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-10, None)


def compute_within_group_distances(embeddings: np.ndarray, metadata: List[Dict]) -> Dict[str, np.ndarray]:
    emb = unit_normalize(embeddings)
    groups: Dict[Tuple[int, str], List[int]] = {}
    for i, m in enumerate(metadata):
        if m["file_type"] != "generation":
            continue
        groups.setdefault((m["paper_id"], m["doc_type"]), []).append(i)

    results = {"infer": [], "target": []}
    for (_, doc_type), indices in groups.items():
        if len(indices) < 2:
            continue
        d = cosine_distances(emb[indices])
        upper = d[np.triu_indices(len(indices), k=1)]
        results[doc_type].extend(upper.tolist())

    return {"infer": np.array(results["infer"]), "target": np.array(results["target"])}


def plot_within_group_combined(model_payloads: Dict[str, Tuple[np.ndarray, List[Dict], np.ndarray]], output_path: Path) -> None:
    model_names = ["Q303-I-None", "Q303-I-Infer", "Q303-I-Target", "Q303-I-Both"]
    short_title = {
        "Q303-I-None": "None",
        "Q303-I-Infer": "Infer",
        "Q303-I-Target": "Target",
        "Q303-I-Both": "Both",
    }
    within = {}
    for name in model_names:
        embeddings, metadata, _ = model_payloads[name]
        within[name] = compute_within_group_distances(embeddings, metadata)

    # Shared fixed-width bins across all subplots.
    all_values = []
    for name in model_names:
        for doc_type in ("target", "infer"):
            arr = within[name][doc_type]
            if arr.size > 0:
                all_values.append(arr)
    if all_values:
        combined = np.concatenate(all_values)
        lo, hi = float(combined.min()), float(combined.max())
        if hi <= lo:
            hi = lo + 1e-6
        bin_edges = np.linspace(lo, hi, 31)
    else:
        bin_edges = np.linspace(0.0, 1.0, 31)

    fig, axes = plt.subplots(2, len(model_names), figsize=(24, 11), sharex="all", sharey="row")
    colors = {"infer": "steelblue", "target": "tomato"}
    row_order = ("target", "infer")
    row_label = {"target": "Target Test Trajectory", "infer": "Infer Test Trajectory"}

    for col, name in enumerate(model_names):
        for row, doc_type in enumerate(row_order):
            ax = axes[row, col]
            data = within[name][doc_type]
            if data.size == 0:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, fontsize=14)
            else:
                ax.hist(data, bins=bin_edges, color=colors[doc_type], alpha=0.78, edgecolor="white")
                ax.axvline(data.mean(), color="black", linestyle="--", linewidth=1.8, label=f"mean={data.mean():.4f}")
                ax.legend(fontsize=12)
            if row == 0:
                ax.set_title(short_title[name], fontsize=20)
            if col == 0:
                ax.set_ylabel(f"{row_label[doc_type]}\nCount", fontsize=16)
            ax.set_xlabel("Cosine Distance", fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Qwen30B-A3B-Instruct: Within-Group Pairwise Distance (Test Trajectories)",
        fontsize=22,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        default=SENTENCE_MODEL,
        help=f"Embedding model name (default: {SENTENCE_MODEL})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help=f"Chunk token length (default: {MAX_TOKENS})",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=STRIDE,
        help=f"Chunk stride (default: {STRIDE})",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to SentenceTransformer for models that require it.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="",
        help="Suffix added to output PNG names (example: jina-v3).",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Recompute embeddings even if cache exists.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs"),
        help="Directory containing Q303-I-* output folders.",
    )
    args = parser.parse_args()
    cache_tag = args.output_suffix.strip() or model_tag(args.model_name)

    base_dir = args.base_dir
    model_paths = {name: base_dir / name for name in MODEL_DIRS}

    need_embedding = args.force_recompute
    if not need_embedding:
        for path in model_paths.values():
            pkl_path = path / f"embeddings__{cache_tag}.pkl"
            if not pkl_path.exists():
                need_embedding = True
                break
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            if not cache_matches_model(
                data,
                model_name=args.model_name,
                max_tokens=args.max_tokens,
                stride=args.stride,
            ):
                need_embedding = True
                break

    embed_model = (
        SentenceTransformer(args.model_name, trust_remote_code=args.trust_remote_code)
        if need_embedding
        else None
    )
    if embed_model is not None:
        embed_model.max_seq_length = max(
            args.max_tokens,
            int(getattr(embed_model, "max_seq_length", args.max_tokens)),
        )

    payloads = {}
    for name in MODEL_DIRS:
        payloads[name] = load_or_create_embeddings(
            model_paths[name],
            embed_model,
            model_name=args.model_name,
            max_tokens=args.max_tokens,
            stride=args.stride,
            force_recompute=args.force_recompute,
            cache_tag=cache_tag,
        )

    suffix = f"_{cache_tag}" if cache_tag else ""
    tsne_out = base_dir / f"Q303-I-models_tsne_visualization_combined{suffix}.png"
    dist_out = base_dir / f"distance_combined{suffix}.png"
    dist_out_legacy = base_dir / f"Q303-I-models_within_group_distance_combined{suffix}.png"

    plot_tsne_combined(payloads, tsne_out)
    plot_within_group_combined(payloads, dist_out)
    plot_within_group_combined(payloads, dist_out_legacy)

    print(f"Saved: {tsne_out}")
    print(f"Saved: {dist_out}")
    print(f"Saved: {dist_out_legacy}")


if __name__ == "__main__":
    main()
