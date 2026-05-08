#!/usr/bin/env python3

import re
import csv
from pathlib import Path
from typing import List, Set, Dict
from collections import Counter

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(
    "/lustre/fs0/scratch/jmooney/sciphi-data/eval/final_example_outputs"
)

OUT_CSV = Path(
    "/lustre/fs0/scratch/jmooney/sciphi-data/eval/citation_statistics/"
    "generation_statistics.csv"
)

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


BRACKET_RE = re.compile(r"\[\[\s*(\d+)\s*\]\]")

# Powers of 2 from 2 to 16
REP_N_VALUES = [2, 4, 8, 16]


# ============================================================
# Utilities
# ============================================================

def extract_citations(text: str) -> List[int]:
    """Return ordered list of citation numbers."""
    return [int(x) for x in BRACKET_RE.findall(text)]


def levenshtein(a: List[int], b: List[int]) -> int:
    """Levenshtein distance between two lists of ints."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        curr[0] = i
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost  # substitution
            )
        prev, curr = curr, prev

    return prev[m]


def jaccard_distance(a: Set[int], b: Set[int]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def tokenize_simple(text: str) -> List[str]:
    """
    Simple whitespace tokenization with lowercasing.
    Fast and sufficient for repetition metrics.
    """
    return text.lower().split()


def compute_rep_n(tokens: List[str], n: int) -> float:
    """
    Compute Rep-n: the fraction of unique n-grams that appear more than once.
    
    This metric is from "The Curious Case of Neural Text Degeneration" 
    (Holtzman et al., 2020) and related work on measuring repetition in 
    neural text generation.
    
    Rep-n = 1 - (|unique n-grams| / |total n-grams|)
    
    A value of 0 means no repetition (all n-grams unique).
    A value approaching 1 means high repetition.
    
    Time complexity: O(len(tokens)) with hashing.
    """
    if len(tokens) < n:
        return 0.0
    
    total_ngrams = len(tokens) - n + 1
    if total_ngrams <= 0:
        return 0.0
    
    # Use tuple hashing for O(1) lookup
    ngram_set = set()
    for i in range(total_ngrams):
        ngram = tuple(tokens[i:i + n])
        ngram_set.add(ngram)
    
    unique_ngrams = len(ngram_set)
    
    # Rep-n = 1 - (unique / total)
    return 1.0 - (unique_ngrams / total_ngrams)


def compute_repetition_metrics(text: str) -> Dict[int, float]:
    """
    Compute Rep-n metrics for all n values in REP_N_VALUES.
    
    Returns:
        Dictionary mapping n -> rep_n value
    """
    tokens = tokenize_simple(text)
    
    results = {}
    for n in REP_N_VALUES:
        results[n] = compute_rep_n(tokens, n)
    
    return results


# ============================================================
# Per-directory aggregation
# ============================================================

DATASET_TYPES = ["target", "infer"]


def aggregate_for_dataset_type(dirpath: Path, dataset_type: str):
    """Aggregate statistics for a single dataset type (target or infer)."""
    gen_files = sorted(dirpath.glob(f"generation_*_{dataset_type}.txt"))
    if not gen_files:
        return None

    # Accumulators
    n = 0

    char_gen = 0.0
    char_gt = 0.0
    char_diff_sum = 0.0
    char_l1_sum = 0.0

    total_citation_diff_sum = 0.0
    total_citation_l1_sum = 0.0

    unique_citation_diff_sum = 0.0
    unique_citation_l1_sum = 0.0

    jaccard_sum = 0.0
    levenshtein_sum = 0.0

    # Single paper metrics (generation only)
    gen_total_citations_sum = 0.0
    gen_unique_citations_sum = 0.0

    # Ground truth paper metrics
    ground_total_citations_sum = 0.0
    ground_unique_citations_sum = 0.0

    # Repetition metrics
    rep_sums = {n_val: 0.0 for n_val in REP_N_VALUES}

    for gen_path in gen_files:
        # Match pattern: generation_{source_id}_{dataset_type}.txt
        m = re.match(rf"generation_(\d+)_{dataset_type}\.txt", gen_path.name)
        if not m:
            continue
        idx = m.group(1)

        gt_path = dirpath / f"ground_truth_{idx}_{dataset_type}.txt"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing {gt_path}")

        gen_text = gen_path.read_text(encoding="utf-8")
        gt_text = gt_path.read_text(encoding="utf-8")

        # ------------------------------------------------
        # (1) + (2) Character distances
        # ------------------------------------------------
        cur_char_gen = len(gen_text)
        cur_char_gt = len(gt_text)
        diff_chars = cur_char_gen - cur_char_gt
        char_diff_sum += diff_chars
        char_l1_sum += abs(diff_chars)
        char_gen += cur_char_gen
        char_gt += cur_char_gt


        # ------------------------------------------------
        # Extract citations
        # ------------------------------------------------
        gen_list = extract_citations(gen_text)
        gt_list = extract_citations(gt_text)

        gen_unique = set(gen_list)
        gt_unique = set(gt_list)

        # ------------------------------------------------
        # Single paper metrics
        # ------------------------------------------------
        gen_total_citations_sum += len(gen_list)
        gen_unique_citations_sum += len(gen_unique)

        ground_total_citations_sum += len(gt_list)
        ground_unique_citations_sum += len(gt_unique)

        # ------------------------------------------------
        # (3) + (4) total citation count diff
        # ------------------------------------------------
        diff_total = len(gen_list) - len(gt_list)
        total_citation_diff_sum += diff_total
        total_citation_l1_sum += abs(diff_total)

        # ------------------------------------------------
        # (5) + (6) unique citation count diff
        # ------------------------------------------------
        diff_unique = len(gen_unique) - len(gt_unique)
        unique_citation_diff_sum += diff_unique
        unique_citation_l1_sum += abs(diff_unique)

        # ------------------------------------------------
        # (7) Jaccard distance
        # ------------------------------------------------
        jaccard_sum += jaccard_distance(gen_unique, gt_unique)

        # ------------------------------------------------
        # (8) Levenshtein distance
        # ------------------------------------------------
        levenshtein_sum += levenshtein(gen_list, gt_list)

        # ------------------------------------------------
        # (9) Repetition metrics
        # ------------------------------------------------
        rep_metrics = compute_repetition_metrics(gen_text)
        for n_val in REP_N_VALUES:
            rep_sums[n_val] += rep_metrics[n_val]

        n += 1

    return {
        "n": n,
        "char_gen": char_gen,
        "char_gt": char_gt,
        "char_diff": char_diff_sum,
        "char_l1": char_l1_sum,
        "total_diff": total_citation_diff_sum,
        "total_l1": total_citation_l1_sum,
        "unique_diff": unique_citation_diff_sum,
        "unique_l1": unique_citation_l1_sum,
        "jaccard": jaccard_sum,
        "lev": levenshtein_sum,
        # Single paper metrics
        "gen_total_citations": gen_total_citations_sum,
        "gen_unique_citations": gen_unique_citations_sum,
        "ground_total_citations": ground_total_citations_sum,
        "ground_unique_citations": ground_unique_citations_sum,
        # Repetition metrics
        "rep_sums": rep_sums,
    }


def aggregate_directory(dirpath: Path):
    """Aggregate statistics for all dataset types, returning suffixed keys."""
    results = {}

    for dtype in DATASET_TYPES:
        res = aggregate_for_dataset_type(dirpath, dtype)
        if res is None:
            continue

        # Add suffixed keys for this dataset type
        for key, value in res.items():
            if key == "rep_sums":
                # Handle nested rep_sums dict
                for n_val, rep_val in value.items():
                    results[f"rep_{n_val}_{dtype}"] = rep_val
            else:
                results[f"{key}_{dtype}"] = value

    if not results:
        return None

    return results


# ============================================================
# Driver
# ============================================================

def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for idx, name in enumerate(EXPERIMENT_DIRS):
        print(f"Processing [{idx + 1}/{len(EXPERIMENT_DIRS)}]: {name}")
        d = BASE_DIR / name
        if not d.exists():
            print(f"[WARN] Missing directory: {d}")
            continue

        res = aggregate_directory(d)
        if res is None:
            print(f"[WARN] No valid file pairs in {name}")
            continue

        row = {"Checkpoint": name}

        # Process each dataset type separately
        for dtype in DATASET_TYPES:
            n_key = f"n_{dtype}"
            if n_key not in res or res[n_key] == 0:
                print(f"[WARN] No valid {dtype} file pairs in {name}")
                continue

            n = res[n_key]

            # Repetition metrics
            for n_val in REP_N_VALUES:
                col_name = f"{n_val}-Gram Repetition Proportion ({dtype})"
                row[col_name] = res[f"rep_{n_val}_{dtype}"] / n

            # Length Metrics
            row.update({
                f"Average Generation Length - chars ({dtype})": res[f"char_gen_{dtype}"] / n,
                f"Average Ground Truth Length - chars ({dtype})": res[f"char_gt_{dtype}"] / n,
                f"Average L1 Length Difference - chars ({dtype})": res[f"char_l1_{dtype}"] / n,
            })

            # Citation metrics
            row.update({
                f"Average Total Citations - Generation ({dtype})": res[f"gen_total_citations_{dtype}"] / n,
                f"Average Total Citations - Ground Truth ({dtype})": res[f"ground_total_citations_{dtype}"] / n,
                f"Average L1 Total Citations Difference ({dtype})": res[f"total_l1_{dtype}"] / n,
                f"Average Unique Citations - Generation ({dtype})": res[f"gen_unique_citations_{dtype}"] / n,
                f"Average Unique Citations - Ground Truth ({dtype})": res[f"ground_unique_citations_{dtype}"] / n,
                f"Average L1 Unique Citations Difference ({dtype})": res[f"unique_l1_{dtype}"] / n,
            })

            # Comparative metrics
            row.update({
                f"Average Jaccard Distance - Citation Set ({dtype})": res[f"jaccard_{dtype}"] / n,
                f"Average Levenshtein Distance - Citation Sequence ({dtype})": res[f"lev_{dtype}"] / n,
            })

        rows.append(row)

    if not rows:
        raise RuntimeError("No results to write.")

    # ------------------------------------------------
    # Write CSV - collect all fieldnames from all rows
    # ------------------------------------------------
    all_fieldnames = set()
    for r in rows:
        all_fieldnames.update(r.keys())

    # Order fieldnames: Checkpoint first, then sorted
    fieldnames = ["Checkpoint"] + sorted(f for f in all_fieldnames if f != "Checkpoint")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\nSaved statistics to:\n  {OUT_CSV}\n")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()