#!/usr/bin/env python3
"""
Faithfulness Evaluation (Cited Papers): Measuring similarity between generated
research plans and the papers cited by the source paper.

This module implements Sentence-level Nearest-Neighbor Similarity (SNS) to measure
how much a generated research plan draws from the cited literature of the original
paper, as opposed to novel content.

Metric Description
------------------
For each sentence s_i in the generated plan P^{(S)}, we compute:
    sim(s_i) = max_{t_j in C} cosine_similarity(embed(s_i), embed(t_j))

where C is the set of sentences from all papers cited by the original target paper.

The final SNS score is the mean of these maximum similarities:
    SNS = (1/|P^{(S)}|) * sum_{s_i in P^{(S)}} sim(s_i)

Interpretation:
- Higher SNS (closer to 1.0): Strong alignment with cited literature (less novel)
- Lower SNS (closer to 0.0): Divergence from cited works (more novel)

This complements faithfulness_novelty_paper.py which compares against the source
paper itself. Together they help understand whether generations are:
1. Faithful to the source paper
2. Drawing heavily from cited works vs. being novel
"""

import json
import re
import csv
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass

import numpy as np

# Sentence splitting and embedding
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("Please install sentence-transformers: pip install sentence-transformers")

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/final_example_outputs")
S2ORC_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/s2orc")
HASH_MAP_PATH = Path("/lustre/fs0/scratch/jmooney/sciphi-data/hash_tables/s2orc_to_file.json")

# Network files directory (per-paper citation networks, much faster than global cited_by_map)
NETWORK_BASE_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/network")

OUT_CSV = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/statistics/faithfulness_novelty_cited.csv")

# Embedding model - all-MiniLM-L6-v2 is fast and effective for semantic similarity
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Minimum sentence length (in characters) to filter out noise
MIN_SENTENCE_LENGTH = 20

# Maximum number of cited papers to use (for memory/time constraints)
MAX_CITED_PAPERS = 50

# Dataset types to evaluate
DATASET_TYPES = ["target", "infer"]

# Experiments to evaluate (same as generation_statistics.py)
EXPERIMENT_DIRS = [
    # Models without any training
    "Q4-I-None",
    "Q303-I-None",
    "G4-I-None",
    "G27-I-None",

    # Models trained on both
    "Q4-I-Both",
    "Q303-I-Both",
    "G4-I-Both",
    "G27-I-Both",
    "Q4-Both",
    "Q32-Both",

    # Models trained on inference only
    "Q4-I-Infer",
    "Q303-I-Infer",
    "G4-I-Infer",
    "G27-I-Infer",
    "Q4-Infer",
    "Q32-Infer",

    # Models trained on target only
    "Q4-I-Target",
    "Q303-I-Target",
    "G4-I-Target",
    "G27-I-Target",
    "Q4-Target",
    "Q32-Target",
]


# ============================================================
# Data Structures
# ============================================================

@dataclass
class CitedFaithfulnessResult:
    """Results for a single generation vs cited papers comparison."""
    paper_id: str
    precision_sns: float  # Generation -> Cited papers similarity
    recall_sns: float     # Cited papers -> Generation similarity
    f1_sns: float         # Harmonic mean
    num_gen_sentences: int
    num_cited_sentences: int
    num_cited_papers: int


# ============================================================
# Utilities
# ============================================================

class S2orcLoader:
    """Loads papers from the S2ORC dataset using the hash map.

    Uses the same path reorganization logic as sensemaking.data_formatter.S2orcReader.
    """

    def __init__(self, s2orc_dir: Path, hash_map_path: Path):
        self.s2orc_dir = s2orc_dir
        self.hash_map = self._load_hash_map(hash_map_path)

    @staticmethod
    def _load_hash_map(path: Path) -> Dict[str, str]:
        """Load the corpus_id -> file_path mapping."""
        print(f"Loading S2ORC hash map from {path}...")
        with open(path, "r") as f:
            return json.load(f)

    def has_paper(self, corpus_id: str) -> bool:
        """Check if a paper exists in the dataset."""
        return corpus_id in self.hash_map

    @staticmethod
    def _reorganize_filename(filename: str) -> Tuple[str, str]:
        """Reorganize filename to match the DGX directory structure.

        Mirrors sensemaking.data_formatter.S2orcReader.reorganize_filename().

        Args:
            filename: Original filename like "file_64_9482.json"

        Returns:
            Tuple of (original_path, new_path) where:
            - original_path: "file_64_94/file_64_9482.json" (bucket = y // 100)
            - new_path: "file_64_94/file_64_82.json" (remainder = y % 100)
        """
        stem = Path(filename).stem  # "file_x_y"
        _, x, y = stem.split("_")
        x = int(x)
        y = int(y)

        # Compute directory bucket
        bucket = y // 100
        remainder = y % 100

        # Build paths - both formats may exist depending on data version
        original_path = f"file_{x}_{bucket}/file_{x}_{y}.json"
        new_path = f"file_{x}_{bucket}/file_{x}_{remainder}.json"

        return original_path, new_path

    def get_paper_path(self, corpus_id: str) -> Optional[Path]:
        """Get the file path for a given corpus ID."""
        old_path = self.hash_map.get(corpus_id)
        if old_path is None:
            return None

        # Extract the parent folder (file_X) and filename from old path
        import os
        last_dir = os.path.split(old_path)[0].split('/')[-1]  # e.g., "file_64"
        filename = os.path.split(old_path)[1]  # e.g., "file_64_9482.json"

        file_location = self.s2orc_dir / last_dir

        # Get both possible reorganized paths
        possible_paths = self._reorganize_filename(filename)

        # Try both paths - some data may use original naming, some may use remainder
        path1 = file_location / possible_paths[0]
        path2 = file_location / possible_paths[1]

        if path1.exists():
            return path1
        elif path2.exists():
            return path2
        else:
            return None

    def load_paper(self, corpus_id: str) -> Optional[Dict]:
        """Load a paper by its corpus ID."""
        path = self.get_paper_path(corpus_id)
        if path is None or not path.exists():
            return None

        try:
            with open(path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return None

    def get_paper_text(self, corpus_id: str) -> Optional[str]:
        """Get the full text of a paper by its corpus ID."""
        paper = self.load_paper(corpus_id)
        if paper is None:
            return None

        return paper.get("content", {}).get("text")


class NetworkLoader:
    """
    Loads per-paper citation networks from individual JSON files.

    Much faster than loading a massive global cited_by_map.json (~5GB) - instead
    loads small per-paper network files on demand.

    Network files are stored at:
        {network_base}/{x_string}/{y_string}/{paper_id}_citation_network.json

    Where:
        x_string = paper_id // (250 * 250)
        y_string = paper_id // 250
    """

    def __init__(self, network_base: Path, s2orc_loader: S2orcLoader):
        self.network_base = network_base
        self.s2orc_loader = s2orc_loader
        print(f"Using per-paper network files from: {network_base}")

    def _get_network_path(self, paper_id: str) -> Path:
        """Get the path to the network file for a given paper ID."""
        pid = int(paper_id)
        x_string = str(pid // (250 * 250))
        y_string = str(pid // 250)
        return self.network_base / x_string / y_string / f"{paper_id}_citation_network.json"

    def _load_network(self, paper_id: str) -> Optional[Dict]:
        """Load network.json for a given paper ID."""
        network_path = self._get_network_path(paper_id)

        try:
            with open(network_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:
            return None
        except Exception:
            return None

    def get_cited_papers(self, paper_id: str) -> List[str]:
        """Get the list of papers cited by the given paper from the network file."""
        network = self._load_network(paper_id)
        if network is None:
            return []

        # Extract target IDs from edges where this paper is the source
        target_ids = []
        edges = network.get('edges', [])

        for edge in edges:
            if str(edge.get('source')) == str(paper_id):
                target_ids.append(str(edge.get('target')))

        return target_ids

    def get_available_cited_papers(self, paper_id: str, max_papers: int = MAX_CITED_PAPERS) -> List[str]:
        """
        Get cited papers that are available in our S2ORC dataset.

        Returns up to max_papers that we can actually load.
        """
        cited = self.get_cited_papers(paper_id)
        available = []

        for cited_id in cited:
            if self.s2orc_loader.has_paper(cited_id):
                available.append(cited_id)
                if len(available) >= max_papers:
                    break

        return available


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex-based approach.
    """
    text = text.strip()

    # First, replace common abbreviations to protect them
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


def compute_sns_score(
    gen_embeddings: np.ndarray,
    cited_embeddings: np.ndarray
) -> Tuple[float, float, float]:
    """Compute Sentence-level Nearest-Neighbor Similarity scores."""
    if len(gen_embeddings) == 0 or len(cited_embeddings) == 0:
        return 0.0, 0.0, 0.0

    sim_matrix = compute_cosine_similarity(gen_embeddings, cited_embeddings)

    precision = float(np.mean(np.max(sim_matrix, axis=1)))
    recall = float(np.mean(np.max(sim_matrix, axis=0)))

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


# ============================================================
# Main Evaluation Logic
# ============================================================

class CitedFaithfulnessEvaluator:
    """Evaluates similarity of generated research plans to cited papers."""

    def __init__(
        self,
        s2orc_loader: S2orcLoader,
        network_loader: NetworkLoader,
        embedding_model_name: str = EMBEDDING_MODEL
    ):
        self.s2orc_loader = s2orc_loader
        self.network_loader = network_loader
        print(f"Loading embedding model: {embedding_model_name}...")
        self.model = SentenceTransformer(embedding_model_name, device="cuda:0")
        print("Embedding model loaded and moved to device.")

    def evaluate_single(
        self,
        generation_text: str,
        paper_id: str
    ) -> Optional[CitedFaithfulnessResult]:
        """
        Evaluate similarity between generation and papers cited by the source paper.
        """
        # Get available cited papers
        cited_paper_ids = self.network_loader.get_available_cited_papers(paper_id)

        if not cited_paper_ids:
            return None

        # Collect all sentences from cited papers
        cited_sentences = []
        for cited_id in cited_paper_ids:
            text = self.s2orc_loader.get_paper_text(cited_id)
            if text:
                cited_sentences.extend(split_into_sentences(text))

        if not cited_sentences:
            return None

        # Split generation into sentences
        gen_sentences = split_into_sentences(generation_text)

        if len(gen_sentences) == 0:
            return None

        # Embed sentences
        gen_embeddings = self.model.encode(gen_sentences, convert_to_numpy=True)
        cited_embeddings = self.model.encode(cited_sentences, convert_to_numpy=True)

        # Compute SNS scores
        precision, recall, f1 = compute_sns_score(gen_embeddings, cited_embeddings)

        return CitedFaithfulnessResult(
            paper_id=paper_id,
            precision_sns=precision,
            recall_sns=recall,
            f1_sns=f1,
            num_gen_sentences=len(gen_sentences),
            num_cited_sentences=len(cited_sentences),
            num_cited_papers=len(cited_paper_ids)
        )

    def evaluate_directory(
        self,
        dirpath: Path,
        dataset_type: str,
        max_samples: Optional[int] = None
    ) -> List[CitedFaithfulnessResult]:
        """Evaluate all generation files in a directory for a specific dataset type."""
        gen_files = sorted(dirpath.glob(f"generation_*_{dataset_type}.txt"))
        if max_samples:
            gen_files = gen_files[:max_samples]

        results = []
        for gen_path in gen_files:
            match = re.match(rf"generation_(\d+)_{dataset_type}\.txt", gen_path.name)
            if not match:
                continue

            paper_id = match.group(1)
            gen_text = gen_path.read_text(encoding="utf-8")

            result = self.evaluate_single(gen_text, paper_id)
            if result:
                results.append(result)

        return results


def aggregate_results(results: List[CitedFaithfulnessResult]) -> Dict[str, float]:
    """Aggregate results for a single experiment."""
    if not results:
        return {}

    n = len(results)

    return {
        "n": n,
        "mean_precision_sns": sum(r.precision_sns for r in results) / n,
        "mean_recall_sns": sum(r.recall_sns for r in results) / n,
        "mean_f1_sns": sum(r.f1_sns for r in results) / n,
        "std_precision_sns": float(np.std([r.precision_sns for r in results])),
        "std_recall_sns": float(np.std([r.recall_sns for r in results])),
        "std_f1_sns": float(np.std([r.f1_sns for r in results])),
        "mean_gen_sentences": sum(r.num_gen_sentences for r in results) / n,
        "mean_cited_sentences": sum(r.num_cited_sentences for r in results) / n,
        "mean_cited_papers": sum(r.num_cited_papers for r in results) / n,
    }


# ============================================================
# Driver
# ============================================================

def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Initialize loader, network loader, and evaluator
    print("Initializing S2ORC loader...")
    s2orc_loader = S2orcLoader(S2ORC_DIR, HASH_MAP_PATH)
    print("Initializing network loader (per-paper citation networks)...")
    network_loader = NetworkLoader(NETWORK_BASE_DIR, s2orc_loader)
    print("Initializing cited faithfulness evaluator...")
    evaluator = CitedFaithfulnessEvaluator(s2orc_loader, network_loader)

    rows = []

    for idx, name in enumerate(EXPERIMENT_DIRS):
        print(f"\nProcessing [{idx + 1}/{len(EXPERIMENT_DIRS)}]: {name}")
        dirpath = BASE_DIR / name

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

            print(f"    Evaluated {len(results)} samples")

            # Aggregate results
            agg = aggregate_results(results)

            # Add suffixed columns for this dataset type
            row.update({
                f"N Samples ({dtype})": agg["n"],
                f"SNS Precision Mean ({dtype})": f"{agg['mean_precision_sns']:.4f}",
                f"SNS Precision Std ({dtype})": f"{agg['std_precision_sns']:.4f}",
                f"SNS Recall Mean ({dtype})": f"{agg['mean_recall_sns']:.4f}",
                f"SNS Recall Std ({dtype})": f"{agg['std_recall_sns']:.4f}",
                f"SNS F1 Mean ({dtype})": f"{agg['mean_f1_sns']:.4f}",
                f"SNS F1 Std ({dtype})": f"{agg['std_f1_sns']:.4f}",
                f"Avg Gen Sentences ({dtype})": f"{agg['mean_gen_sentences']:.1f}",
                f"Avg Cited Sentences ({dtype})": f"{agg['mean_cited_sentences']:.1f}",
                f"Avg Cited Papers ({dtype})": f"{agg['mean_cited_papers']:.1f}",
            })

            # Print summary
            print(f"    SNS Precision: {agg['mean_precision_sns']:.4f} +/- {agg['std_precision_sns']:.4f}")
            print(f"    SNS Recall: {agg['mean_recall_sns']:.4f} +/- {agg['std_recall_sns']:.4f}")
            print(f"    SNS F1: {agg['mean_f1_sns']:.4f} +/- {agg['std_f1_sns']:.4f}")
            print(f"    Avg cited papers: {agg['mean_cited_papers']:.1f}")

        rows.append(row)

    if not rows:
        raise RuntimeError("No results to write.")

    # Write CSV - collect all fieldnames from all rows
    all_fieldnames = set()
    for r in rows:
        all_fieldnames.update(r.keys())

    fieldnames = ["Checkpoint"] + sorted(f for f in all_fieldnames if f != "Checkpoint")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\nSaved cited faithfulness statistics to:\n  {OUT_CSV}\n")


if __name__ == "__main__":
    main()
