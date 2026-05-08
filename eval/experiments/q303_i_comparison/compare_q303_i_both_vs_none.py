#!/usr/bin/env python3
"""
Compare Q303-I-Both and Q303-I-None in a side-by-side t-SNE plot.
"""

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_distances


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 384
STRIDE = 192
DISPLAY_CLUSTERS_PER_TYPE = 10
GENERATION_MARKER_SIZE = 120
GROUND_TRUTH_MARKER_SIZE = 420
AXIS_LABEL_FONT_SIZE = 20
TICK_LABEL_FONT_SIZE = 17
LEGEND_FONT_SIZE = 16
PANEL_TITLE_FONT_SIZE = 22
SUPTITLE_FONT_SIZE = 24
TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = 42


def cache_matches_model(data: Dict, model_name: str, max_tokens: int, stride: int) -> bool:
    return (
        data.get("embedding_model") == model_name
        and data.get("max_tokens") == max_tokens
        and data.get("stride") == stride
    )


def load_payload(directory: Path, model_name: str, max_tokens: int, stride: int) -> Tuple[np.ndarray, List[Dict]]:
    pkl_path = directory / "embeddings.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if not cache_matches_model(data, model_name=model_name, max_tokens=max_tokens, stride=stride):
        raise RuntimeError(
            f"{pkl_path} does not match model={model_name}, max_tokens={max_tokens}, stride={stride}."
        )

    return data["embeddings"], data["metadata"]


def select_display_paper_ids(metadata: List[Dict], doc_type: str, n_clusters: int = DISPLAY_CLUSTERS_PER_TYPE) -> List[int]:
    paper_ids = sorted({m["paper_id"] for m in metadata if m["file_type"] == "ground_truth" and m["doc_type"] == doc_type})
    if len(paper_ids) <= n_clusters:
        return paper_ids

    positions = np.linspace(0, len(paper_ids) - 1, num=n_clusters)
    selected: List[int] = []
    for position in positions:
        paper_id = paper_ids[int(round(position))]
        if paper_id not in selected:
            selected.append(paper_id)

    if len(selected) < n_clusters:
        for paper_id in paper_ids:
            if paper_id not in selected:
                selected.append(paper_id)
            if len(selected) == n_clusters:
                break

    return selected


def unit_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-10, None)


def compute_summary_metrics(embeddings: np.ndarray, metadata: List[Dict], selected: set[Tuple[str, int]]) -> Dict[str, Dict[str, float]]:
    emb = unit_normalize(embeddings)
    gt_lookup = {
        (m["paper_id"], m["doc_type"]): idx
        for idx, m in enumerate(metadata)
        if m["file_type"] == "ground_truth" and (m["doc_type"], m["paper_id"]) in selected
    }

    grouped_generations: Dict[Tuple[int, str], List[int]] = {}
    for idx, meta in enumerate(metadata):
        if meta["file_type"] != "generation":
            continue
        key = (meta["doc_type"], meta["paper_id"])
        if key not in selected:
            continue
        grouped_generations.setdefault((meta["paper_id"], meta["doc_type"]), []).append(idx)

    summary: Dict[str, Dict[str, float]] = {}
    for doc_type in ("infer", "target"):
        within_group = []
        gen_to_gt = []
        for (paper_id, grouped_doc_type), indices in grouped_generations.items():
            if grouped_doc_type != doc_type:
                continue

            gt_idx = gt_lookup.get((paper_id, doc_type))
            if gt_idx is not None:
                dists = cosine_distances(emb[indices], emb[[gt_idx]]).reshape(-1)
                gen_to_gt.extend(dists.tolist())
            if len(indices) >= 2:
                pairwise = cosine_distances(emb[indices])
                upper = pairwise[np.triu_indices(len(indices), k=1)]
                within_group.extend(upper.tolist())

        summary[doc_type] = {
            "clusters": sum(1 for selected_doc_type, _ in selected if selected_doc_type == doc_type),
            "within_group_mean": float(np.mean(within_group)) if within_group else 0.0,
            "gen_to_gt_mean": float(np.mean(gen_to_gt)) if gen_to_gt else 0.0,
        }

    return summary


def collect_selected_indices(metadata: List[Dict], selected: set[Tuple[str, int]]) -> Tuple[List[int], List[int], List[int]]:
    subset_indices = [
        idx for idx, meta in enumerate(metadata)
        if (meta["doc_type"], meta["paper_id"]) in selected and meta["file_type"] in {"generation", "ground_truth"}
    ]
    gt_indices = [idx for idx in subset_indices if metadata[idx]["file_type"] == "ground_truth"]
    gen_indices = [idx for idx in subset_indices if metadata[idx]["file_type"] == "generation"]
    return subset_indices, gt_indices, gen_indices


def assert_selected_clusters_present(metadata: List[Dict], selected: set[Tuple[str, int]], label: str) -> None:
    available = {
        (meta["doc_type"], meta["paper_id"])
        for meta in metadata
        if meta["file_type"] == "ground_truth"
    }
    missing = sorted(selected - available)
    if missing:
        raise RuntimeError(f"{label} is missing selected clusters: {missing}")


def apply_joint_tsne(embeddings: np.ndarray) -> np.ndarray:
    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        random_state=TSNE_RANDOM_STATE,
        max_iter=1000,
        verbose=1,
    )
    return tsne.fit_transform(embeddings)


def plot_panel(
    ax: plt.Axes,
    title: str,
    tsne_coords: np.ndarray,
    metadata: List[Dict],
    subset_indices: List[int],
    gt_indices: List[int],
    gen_indices: List[int],
) -> None:
    local_index = {meta_idx: idx for idx, meta_idx in enumerate(subset_indices)}
    gt_lookup = {(metadata[idx]["paper_id"], metadata[idx]["doc_type"]): local_index[idx] for idx in gt_indices}

    for gen_idx in gen_indices:
        key = (metadata[gen_idx]["paper_id"], metadata[gen_idx]["doc_type"])
        gt_idx = gt_lookup.get(key)
        if gt_idx is None:
            continue
        ax.plot(
            [tsne_coords[gt_idx, 0], tsne_coords[local_index[gen_idx], 0]],
            [tsne_coords[gt_idx, 1], tsne_coords[local_index[gen_idx], 1]],
            color="gray",
            alpha=0.22,
            linewidth=0.6,
            zorder=1,
        )

    colors = {"infer": "royalblue", "target": "tomato"}
    for doc_type in ("infer", "target"):
        doc_gen = [local_index[idx] for idx in gen_indices if metadata[idx]["doc_type"] == doc_type]
        doc_gt = [local_index[idx] for idx in gt_indices if metadata[idx]["doc_type"] == doc_type]
        if doc_gen:
            ax.scatter(
                tsne_coords[doc_gen, 0],
                tsne_coords[doc_gen, 1],
                c=colors[doc_type],
                marker="o",
                s=GENERATION_MARKER_SIZE,
                alpha=0.64,
                zorder=2,
                label=f"Generation ({doc_type})",
            )
        if doc_gt:
            ax.scatter(
                tsne_coords[doc_gt, 0],
                tsne_coords[doc_gt, 1],
                c=colors[doc_type],
                marker="*",
                s=GROUND_TRUTH_MARKER_SIZE,
                alpha=0.95,
                zorder=3,
                edgecolors="black",
                linewidths=0.7,
                label=f"Ground Truth ({doc_type})",
            )

    ax.set_title(title, fontsize=PANEL_TITLE_FONT_SIZE)
    ax.set_xlabel("t-SNE 1", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel("t-SNE 2", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--output-name", default="Q303-I-both-vs-none_tsne_comparison.png")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs"),
    )
    args = parser.parse_args()

    base_dir = args.base_dir
    both_dir = base_dir / "Q303-I-Both"
    none_dir = base_dir / "Q303-I-None"

    both_embeddings, both_metadata = load_payload(
        both_dir, model_name=args.model_name, max_tokens=args.max_tokens, stride=args.stride
    )
    none_embeddings, none_metadata = load_payload(
        none_dir, model_name=args.model_name, max_tokens=args.max_tokens, stride=args.stride
    )

    infer_ids = select_display_paper_ids(both_metadata, "infer")
    target_ids = select_display_paper_ids(both_metadata, "target")
    selected = {
        (doc_type, paper_id)
        for doc_type, ids in (("infer", infer_ids), ("target", target_ids))
        for paper_id in ids
    }
    assert_selected_clusters_present(both_metadata, selected, "Q303-I-Both")
    assert_selected_clusters_present(none_metadata, selected, "Q303-I-None")

    both_subset_indices, both_gt_indices, both_gen_indices = collect_selected_indices(both_metadata, selected)
    none_subset_indices, none_gt_indices, none_gen_indices = collect_selected_indices(none_metadata, selected)

    joint_embeddings = np.concatenate(
        [none_embeddings[none_subset_indices], both_embeddings[both_subset_indices]],
        axis=0,
    )
    print(f"Applying joint t-SNE to {len(joint_embeddings)} selected points")
    joint_tsne = apply_joint_tsne(joint_embeddings)
    none_tsne = joint_tsne[:len(none_subset_indices)]
    both_tsne = joint_tsne[len(none_subset_indices):]

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    fig.suptitle("Q303-I Diversity Comparison: None vs Both", fontsize=SUPTITLE_FONT_SIZE)

    plot_panel(axes[0], "None", none_tsne, none_metadata, none_subset_indices, none_gt_indices, none_gen_indices)
    plot_panel(axes[1], "Both", both_tsne, both_metadata, both_subset_indices, both_gt_indices, both_gen_indices)

    plt.tight_layout()
    output_path = base_dir / args.output_name
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    none_summary = compute_summary_metrics(none_embeddings, none_metadata, selected)
    both_summary = compute_summary_metrics(both_embeddings, both_metadata, selected)
    for label, summary in (("None", none_summary), ("Both", both_summary)):
        for doc_type in ("infer", "target"):
            print(
                f"{label:4s} {doc_type:6s} clusters={summary[doc_type]['clusters']:2d} "
                f"within_group_mean={summary[doc_type]['within_group_mean']:.4f} "
                f"gen_to_gt_mean={summary[doc_type]['gen_to_gt_mean']:.4f}"
            )


if __name__ == "__main__":
    main()
