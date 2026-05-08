#!/usr/bin/env python3
"""
Output Diversity Evaluation: Measuring consistency/diversity across multiple
generations from the same input.

This module computes pairwise semantic similarity between multiple samples
generated from the same input prompt, using sentence-level embeddings.

Metric Description
------------------
For each input, we generate N samples (default: 5). We then compute pairwise
similarity between all sample pairs using sentence-level nearest-neighbor
similarity (similar to the faithfulness metric).

For samples S_i and S_j from the same input:
    pairwise_sim(S_i, S_j) = F1_SNS(S_i, S_j)

where F1_SNS is the harmonic mean of:
- Precision: mean max cosine similarity from S_i sentences to S_j sentences
- Recall: mean max cosine similarity from S_j sentences to S_i sentences

The final diversity metrics are:
- Mean Pairwise Similarity: Average similarity across all pairs
- Std Pairwise Similarity: Standard deviation of pairwise similarities
- Min/Max Pairwise Similarity: Range of similarities

Interpretation:
- Higher similarity (closer to 1.0): Model outputs are consistent/deterministic
- Lower similarity (closer to 0.0): Model outputs are diverse/stochastic

This helps understand model calibration and whether outputs are reliable
across multiple sampling runs.
"""

import argparse
import re
import csv
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from itertools import combinations

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("Please install sentence-transformers: pip install sentence-transformers")

try:
    from eval.common.paper_registry import DEFAULT_EMBEDDING_MODEL, DIVERSITY_OUTPUT_ROOT, paper_model_directories
except Exception:
    from common.paper_registry import DEFAULT_EMBEDDING_MODEL, DIVERSITY_OUTPUT_ROOT, paper_model_directories

# ============================================================
# Configuration
# ============================================================

BASE_DIR = DIVERSITY_OUTPUT_ROOT
OUT_CSV = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/statistics/output_diversity.csv")

# Embedding model
EMBEDDING_MODEL = DEFAULT_EMBEDDING_MODEL

# Minimum sentence length (in characters) to filter out noise
MIN_SENTENCE_LENGTH = 20

# Number of samples per input
NUM_SAMPLES = 5

# Dataset types to evaluate
DATASET_TYPES = ["target", "infer"]

# Experiments to evaluate
EXPERIMENT_DIRS = paper_model_directories()


# ============================================================
# Data Structures
# ============================================================

@dataclass
class DiversityResult:
    """Results for a single input's multiple samples."""
    paper_id: str
    num_samples: int
    num_pairs: int
    mean_pairwise_sim: float
    std_pairwise_sim: float
    min_pairwise_sim: float
    max_pairwise_sim: float
    mean_sentences_per_sample: float


# ============================================================
# Utilities
# ============================================================

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using regex-based approach."""
    text = text.strip()

    # Protect common abbreviations
    protected = text
    abbreviations = [
        (r'Mr\.', 'Mr_PROTECTED_'),
        (r'Mrs\.', 'Mrs_PROTECTED_'),
        (r'Dr\.', 'Dr_PROTECTED_'),
        (r'Prof\.', 'Prof_PROTECTED_'),
        (r'e\.g\.', 'eg_PROTECTED_'),
        (r'i\.e\.', 'ie_PROTECTED_'),
        (r'et al\.', 'etal_PROTECTED_'),
        (r'etc\.', 'etc_PROTECTED_'),
        (r'vs\.', 'vs_PROTECTED_'),
        (r'Fig\.', 'Fig_PROTECTED_'),
        (r'Eq\.', 'Eq_PROTECTED_'),
    ]

    for pattern, replacement in abbreviations:
        protected = re.sub(pattern, replacement, protected)

    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', protected)

    # Restore abbreviations and clean up
    result = []
    for sent in sentences:
        for pattern, replacement in abbreviations:
            sent = sent.replace(replacement, pattern.replace(r'\.', '.'))

        sent = ' '.join(sent.split())

        if len(sent) >= MIN_SENTENCE_LENGTH:
            result.append(sent)

    return result


def compute_cosine_similarity(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between two sets of embeddings."""
    norm1 = embeddings1 / (np.linalg.norm(embeddings1, axis=1, keepdims=True) + 1e-8)
    norm2 = embeddings2 / (np.linalg.norm(embeddings2, axis=1, keepdims=True) + 1e-8)
    return np.dot(norm1, norm2.T)


def compute_pairwise_sns(
    embeddings1: np.ndarray,
    embeddings2: np.ndarray
) -> float:
    """
    Compute F1 SNS score between two sets of sentence embeddings.

    Returns the harmonic mean of precision (1->2) and recall (2->1).
    """
    if len(embeddings1) == 0 or len(embeddings2) == 0:
        return 0.0

    sim_matrix = compute_cosine_similarity(embeddings1, embeddings2)

    # Precision: For each sentence in set 1, max similarity to any in set 2
    precision = float(np.mean(np.max(sim_matrix, axis=1)))

    # Recall: For each sentence in set 2, max similarity to any in set 1
    recall = float(np.mean(np.max(sim_matrix, axis=0)))

    # F1: Harmonic mean
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return f1


# ============================================================
# Main Evaluation Logic
# ============================================================

class DiversityEvaluator:
    """Evaluates diversity across multiple samples from the same input."""

    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL):
        print(f"Loading embedding model: {embedding_model_name}...")
        self.model = SentenceTransformer(embedding_model_name, device="cuda:0", trust_remote_code=True)
        print("Embedding model loaded.")

    def evaluate_samples(
        self,
        sample_texts: List[str],
        paper_id: str
    ) -> Optional[DiversityResult]:
        """
        Evaluate diversity across multiple samples for a single input.

        Args:
            sample_texts: List of generated texts (one per sample)
            paper_id: The source paper ID

        Returns:
            DiversityResult or None if insufficient valid samples
        """
        # Split each sample into sentences and embed
        sample_embeddings = []
        sentence_counts = []

        for text in sample_texts:
            sentences = split_into_sentences(text)
            if len(sentences) == 0:
                continue

            embeddings = self.model.encode(sentences, convert_to_numpy=True)
            sample_embeddings.append(embeddings)
            sentence_counts.append(len(sentences))

        if len(sample_embeddings) < 2:
            return None

        # Compute pairwise similarities between all sample pairs
        pairwise_sims = []
        for i, j in combinations(range(len(sample_embeddings)), 2):
            sim = compute_pairwise_sns(sample_embeddings[i], sample_embeddings[j])
            pairwise_sims.append(sim)

        if len(pairwise_sims) == 0:
            return None

        return DiversityResult(
            paper_id=paper_id,
            num_samples=len(sample_embeddings),
            num_pairs=len(pairwise_sims),
            mean_pairwise_sim=float(np.mean(pairwise_sims)),
            std_pairwise_sim=float(np.std(pairwise_sims)),
            min_pairwise_sim=float(np.min(pairwise_sims)),
            max_pairwise_sim=float(np.max(pairwise_sims)),
            mean_sentences_per_sample=float(np.mean(sentence_counts))
        )

    def evaluate_directory(
        self,
        dirpath: Path,
        dataset_type: str
    ) -> List[DiversityResult]:
        """
        Evaluate all multi-sample generations in a directory.

        Looks for files matching: generation_{paper_id}_{dataset_type}_sample{N}.txt
        """
        # Find all unique paper IDs for this dataset type
        pattern = rf"generation_(.+)_{dataset_type}_sample\d+\.txt"
        paper_ids = set()

        for f in dirpath.glob(f"generation_*_{dataset_type}_sample*.txt"):
            match = re.match(pattern, f.name)
            if match:
                paper_ids.add(match.group(1))

        results = []
        for paper_id in sorted(paper_ids):
            # Load all samples for this paper
            sample_texts = []
            for sample_idx in range(NUM_SAMPLES):
                sample_path = dirpath / f"generation_{paper_id}_{dataset_type}_sample{sample_idx}.txt"
                if sample_path.exists():
                    sample_texts.append(sample_path.read_text(encoding="utf-8"))

            if len(sample_texts) >= 2:
                result = self.evaluate_samples(sample_texts, paper_id)
                if result:
                    results.append(result)

        return results


def aggregate_results(results: List[DiversityResult]) -> Dict[str, float]:
    """Aggregate results for a single experiment."""
    if not results:
        return {}

    n = len(results)

    return {
        "n": n,
        "mean_pairwise_sim": sum(r.mean_pairwise_sim for r in results) / n,
        "std_pairwise_sim_across_inputs": float(np.std([r.mean_pairwise_sim for r in results])),
        "mean_within_input_std": sum(r.std_pairwise_sim for r in results) / n,
        "mean_min_sim": sum(r.min_pairwise_sim for r in results) / n,
        "mean_max_sim": sum(r.max_pairwise_sim for r in results) / n,
        "mean_sentences_per_sample": sum(r.mean_sentences_per_sample for r in results) / n,
        "mean_num_samples": sum(r.num_samples for r in results) / n,
    }


# ============================================================
# Driver
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--experiment-dirs", default=",".join(EXPERIMENT_DIRS))
    args = parser.parse_args()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    print("Initializing diversity evaluator...")
    evaluator = DiversityEvaluator(args.embedding_model)

    rows = []

    experiment_dirs = [item.strip() for item in args.experiment_dirs.split(",") if item.strip()]
    for idx, name in enumerate(experiment_dirs):
        print(f"\nProcessing [{idx + 1}/{len(experiment_dirs)}]: {name}")
        dirpath = args.base_dir / name

        if not dirpath.exists():
            print(f"  [WARN] Missing directory: {dirpath}")
            continue

        row = {"Checkpoint": name}

        # Evaluate each dataset type separately
        for dtype in DATASET_TYPES:
            print(f"  Evaluating {dtype} dataset...")
            results = evaluator.evaluate_directory(dirpath, dtype)

            if not results:
                print(f"    [WARN] No valid {dtype} results for {name}")
                continue

            print(f"    Evaluated {len(results)} inputs with multiple samples")

            # Aggregate results
            agg = aggregate_results(results)

            # Add suffixed columns for this dataset type
            row.update({
                f"N Inputs ({dtype})": agg["n"],
                f"Mean Pairwise Sim ({dtype})": f"{agg['mean_pairwise_sim']:.4f}",
                f"Std Across Inputs ({dtype})": f"{agg['std_pairwise_sim_across_inputs']:.4f}",
                f"Mean Within-Input Std ({dtype})": f"{agg['mean_within_input_std']:.4f}",
                f"Mean Min Sim ({dtype})": f"{agg['mean_min_sim']:.4f}",
                f"Mean Max Sim ({dtype})": f"{agg['mean_max_sim']:.4f}",
                f"Mean Sentences/Sample ({dtype})": f"{agg['mean_sentences_per_sample']:.1f}",
                f"Mean Samples/Input ({dtype})": f"{agg['mean_num_samples']:.1f}",
            })

            # Print summary
            print(f"    Mean Pairwise Similarity: {agg['mean_pairwise_sim']:.4f}")
            print(f"    Std Across Inputs: {agg['std_pairwise_sim_across_inputs']:.4f}")
            print(f"    Mean Within-Input Std: {agg['mean_within_input_std']:.4f}")

        rows.append(row)

    if not rows:
        raise RuntimeError("No results to write.")

    # Write CSV
    all_fieldnames = set()
    for r in rows:
        all_fieldnames.update(r.keys())

    fieldnames = ["Checkpoint"] + sorted(f for f in all_fieldnames if f != "Checkpoint")

    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\nSaved diversity statistics to:\n  {args.out_csv}\n")


if __name__ == "__main__":
    main()
