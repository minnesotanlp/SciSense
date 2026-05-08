#!/usr/bin/env python3
"""Visualize walk-sweep embedding metrics from analysis cache."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

DEFAULT_CACHE_ROOT = Path(
    "/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_walk_outputs/analysis_cache/walk_embedding_metrics_v1"
)
DEFAULT_OUT_DIR = DEFAULT_CACHE_ROOT / "plots"
DEFAULT_MODELS = ["Q303-I-None", "Q303-I-Both", "Q303-I-Infer", "Q303-I-Target"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_root", type=Path, default=DEFAULT_CACHE_ROOT)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    p.add_argument("--tsne_model", type=str, default="Q303-I-Both")
    p.add_argument("--steps", type=str, default=None)
    p.add_argument("--tsne_random_state", type=int, default=42)
    return p.parse_args()


def parse_models(models_arg: str) -> List[str]:
    return [m.strip() for m in models_arg.split(",") if m.strip()]


def parse_steps(steps_arg: str | None) -> List[int] | None:
    if not steps_arg:
        return None
    return sorted(set(int(x.strip()) for x in steps_arg.split(",") if x.strip()))


def load_metrics(cache_root: Path, model: str) -> Dict[int, Dict]:
    out: Dict[int, Dict] = {}
    for step_dir in sorted((cache_root / model).glob("walk_steps_*")):
        try:
            step = int(step_dir.name.split("_")[-1])
        except Exception:
            continue
        mpath = step_dir / "distance_metrics.json"
        cpath = step_dir / "input_consistency.json"
        if not mpath.exists() or not cpath.exists():
            continue
        out[step] = {
            "metrics": json.loads(mpath.read_text(encoding="utf-8")),
            "consistency": json.loads(cpath.read_text(encoding="utf-8")),
            "step_dir": step_dir,
        }
    return out


def plot_line_metric(
    metrics_by_model: Dict[str, Dict[int, Dict]],
    field: str,
    ylabel: str,
    out_path: Path,
    title: str,
) -> None:
    models = list(metrics_by_model.keys())
    n_models = len(models)
    ncols = 2
    nrows = ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4.8 * nrows), squeeze=False)

    for i, model in enumerate(models):
        ax = axes[i // ncols][i % ncols]
        step_map = metrics_by_model[model]
        steps = sorted(step_map)

        infer_y = []
        target_y = []
        for s in steps:
            m = step_map[s]["metrics"][field]
            infer_y.append(m["infer"]["mean"])
            target_y.append(m["target"]["mean"])

        ax.plot(steps, infer_y, marker="o", color="royalblue", label="Infer")
        ax.plot(steps, target_y, marker="o", color="tomato", label="Target")
        ax.set_title(model)
        ax.set_xlabel("Walk Value")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Hide empty axes
    for j in range(n_models, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_step_embeddings(step_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(step_dir / "embeddings__bge-m3.npz", allow_pickle=True)
    return data["embeddings"], data["paper_ids"], data["doc_types"], data["file_types"]


def plot_tsne_by_step(
    cache_root: Path,
    model: str,
    steps: List[int],
    out_path: Path,
    tsne_random_state: int,
) -> None:
    ncols = 3
    nrows = ceil(len(steps) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)

    for i, step in enumerate(steps):
        ax = axes[i // ncols][i % ncols]
        step_dir = cache_root / model / f"walk_steps_{step}"
        emb, paper_ids, doc_types, file_types = load_step_embeddings(step_dir)

        n = emb.shape[0]
        if n < 3:
            ax.text(0.5, 0.5, "Not enough points", transform=ax.transAxes, ha="center")
            ax.set_title(f"walk={step}")
            continue

        perplexity = min(30, max(5, n // 8))
        if perplexity >= n:
            perplexity = max(2, n - 1)

        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=tsne_random_state, max_iter=1000)
        coords = tsne.fit_transform(emb)

        # Build GT lookup for connecting lines
        gt_lookup = {}
        for idx in range(n):
            if file_types[idx] == "ground_truth":
                gt_lookup[(int(paper_ids[idx]), str(doc_types[idx]))] = idx

        colors = {"infer": "royalblue", "target": "tomato"}
        for dtype in ("infer", "target"):
            gen_idx = [idx for idx in range(n) if file_types[idx] == "generation" and str(doc_types[idx]) == dtype]
            gt_idx = [idx for idx in range(n) if file_types[idx] == "ground_truth" and str(doc_types[idx]) == dtype]

            # Connection from generation to its GT
            for gi in gen_idx:
                key = (int(paper_ids[gi]), str(doc_types[gi]))
                gti = gt_lookup.get(key)
                if gti is None:
                    continue
                ax.plot(
                    [coords[gti, 0], coords[gi, 0]],
                    [coords[gti, 1], coords[gi, 1]],
                    color="gray",
                    alpha=0.20,
                    linewidth=0.5,
                    zorder=1,
                )

            if gen_idx:
                ax.scatter(coords[gen_idx, 0], coords[gen_idx, 1], s=18, alpha=0.60, c=colors[dtype], label=f"Gen {dtype}")
            if gt_idx:
                ax.scatter(
                    coords[gt_idx, 0],
                    coords[gt_idx, 1],
                    s=120,
                    marker="*",
                    edgecolors="black",
                    linewidths=0.5,
                    c=colors[dtype],
                    label=f"GT {dtype}",
                )

        ax.set_title(f"walk={step}")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(True, alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8)

    for j in range(len(steps), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(f"t-SNE by Walk Step ({model})", fontsize=14)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    models = parse_models(args.models)
    requested_steps = parse_steps(args.steps)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metrics_by_model: Dict[str, Dict[int, Dict]] = {}
    consistency_summary = {}

    for model in models:
        step_map = load_metrics(args.cache_root, model)
        if requested_steps is not None:
            step_map = {s: v for s, v in step_map.items() if s in requested_steps}
        if not step_map:
            continue

        metrics_by_model[model] = step_map
        consistency_summary[model] = {
            "steps": sorted(step_map),
            "all_steps_ok": all(step_map[s]["consistency"].get("ok", False) for s in step_map),
            "bad_steps": [s for s in sorted(step_map) if not step_map[s]["consistency"].get("ok", False)],
        }

    if not metrics_by_model:
        raise RuntimeError("No cached metrics found for selected models/steps")

    within_path = args.out_dir / "within_group_mean_distance_by_walk.png"
    truth_path = args.out_dir / "distance_to_truth_mean_by_walk.png"
    tsne_path = args.out_dir / "tsne_by_step_q303-i-both.png"

    plot_line_metric(
        metrics_by_model,
        field="within_group_mean",
        ylabel="Mean Within-Group Pairwise Cosine Distance",
        out_path=within_path,
        title="Within-Group Mean Distance vs Walk Value",
    )
    plot_line_metric(
        metrics_by_model,
        field="to_truth_mean",
        ylabel="Mean Cosine Distance to Ground Truth",
        out_path=truth_path,
        title="Distance-to-Truth Mean vs Walk Value",
    )

    if args.tsne_model not in metrics_by_model:
        raise RuntimeError(
            f"No cached metrics for tsne model '{args.tsne_model}'. Available: {sorted(metrics_by_model)}"
        )

    tsne_steps = sorted(metrics_by_model[args.tsne_model])
    plot_tsne_by_step(
        cache_root=args.cache_root,
        model=args.tsne_model,
        steps=tsne_steps,
        out_path=tsne_path,
        tsne_random_state=args.tsne_random_state,
    )

    manifest = {
        "cache_root": str(args.cache_root),
        "models": sorted(metrics_by_model),
        "tsne_model": args.tsne_model,
        "tsne_steps": tsne_steps,
        "plots": {
            "within_group": str(within_path),
            "distance_to_truth": str(truth_path),
            "tsne": str(tsne_path),
        },
        "consistency_summary": consistency_summary,
        "note": "Inputs are constant for each 5-sample group iff all_steps_ok=true and bad_steps is empty.",
    }
    (args.out_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved: {within_path}")
    print(f"Saved: {truth_path}")
    print(f"Saved: {tsne_path}")
    print(f"Saved: {args.out_dir / 'plot_manifest.json'}")


if __name__ == "__main__":
    main()
