#!/usr/bin/env python3

import os
import json

# -----------------------------
# Configuration
# -----------------------------
JSON_PATH = "/home/jmooney/sciphi-prod/sensemaking/starting_indices.json"

DIRS = [
    "/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/research_plan/full",
    "/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/inferred_research_plan/full",
]

# -----------------------------
# Collect .md filenames
# -----------------------------
def collect_md_indices(base_dirs):
    indices = set()

    for base_dir in base_dirs:
        for root, _, files in os.walk(base_dir):
            for f in files:
                if f.endswith(".md"):
                    indices.add(f[:-3])  # strip ".md"

    return indices


# -----------------------------
# Load JSON indices
# -----------------------------
def load_json_indices(path):
    with open(path, "r") as f:
        data = json.load(f)

    # Ensure everything is string
    return set(str(x) for x in data)


# -----------------------------
# Main
# -----------------------------
def main():
    print("Scanning directories for .md files...")
    md_indices = collect_md_indices(DIRS)
    print(f"Found {len(md_indices)} unique .md indices")

    print("Loading JSON indices...")
    json_indices = load_json_indices(JSON_PATH)
    print(f"Loaded {len(json_indices)} indices from JSON")

    # Compute difference
    missing = sorted(json_indices - md_indices, key=int)

    print("\nResults")
    print("-------")
    print(f"Indices in JSON but NOT present in directories: {len(missing)}")

    # Print sample
    if missing:
        print("Sample missing indices (first 20):")
        print(missing[:20])
    else:
        print("No missing indices found.")


if __name__ == "__main__":
    main()
