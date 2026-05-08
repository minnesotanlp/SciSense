#!/usr/bin/env python3
"""
find_github_occurrences_with_sampling.py

1) Scan the allenai/peS2o v2 “train” split from START_IDX onward.
2) Extract every GitHub‐variant hit into hits_ds (one row per hit, keeping text).
3) Write all hits to Parquet.
4) Shuffle+sample ~2000 hits and write that to CSV.
"""

import re
from datasets import load_dataset
import pandas as pd
import re, itertools, pyarrow as pa, pyarrow.parquet as pq

NUM_PROC = 64
# 1) Variations + single regex
GH_VARIATIONS = [
    "GitHub", "github", "GITHUB", "gitHub",
    "git hub", "Git Hub", "git-hub", "Git-Hub", "git_hub", "Git_Hub",
]
pattern = re.compile("|".join(re.escape(v) for v in GH_VARIATIONS))

# 2) Where to start
START_IDX = 30569017
BATCH_SIZE = 1_000 

def extract_hits(example):
    text = example.get("text","")
    counts = {}
    for m in pattern.finditer(text):
        counts[m.group(0)] = counts.get(m.group(0),0) + 1
    total = sum(counts.values())
    return total, "--".join(counts.keys())


def extract_github_occurrences_df(out_parquet=""):
    ds = load_dataset("allenai/peS2o", "v2", split="train")
    total = len(ds)
    print(f"Selecting records {START_IDX}–{total-1} of {total}")
    ds = ds.select(range(START_IDX, total))
    
    writer = None
    batch  = []

    print(f"Starting the extraction loop")
    for offset, example in enumerate(ds):
        if offset % 100_000 == 0:
            print(f"Processing {offset} / {total-START_IDX} examples...")
        total, variations = extract_hits(example)

        # skip if no occurrences
        if total == 0:
            continue

        # Merge hit info back into the full example
        rec = dict(example)             # all original columns
        rec["count"]      = total
        rec["variations"] = variations
        rec["idx"]        = START_IDX+offset

        batch.append(rec)

        if len(batch) >= BATCH_SIZE:
            table = pa.Table.from_pylist(batch)
            if writer is None:
                writer = pq.ParquetWriter(out_parquet,
                                          table.schema,
                                          compression="snappy")
            writer.write_table(table)
            batch.clear()

    # final flush
    if batch:
        table = pa.Table.from_pylist(batch)
        if writer is None:
            writer = pq.ParquetWriter(out_parquet,
                                      table.schema,
                                      compression="snappy")
        writer.write_table(table)

    if writer:
        writer.close()
        
def simplify_df(gh_occurences_df="dataset/github_occurrences.parquet",):
    # load the original parquet
    df = pd.read_parquet(gh_occurences_df)

    # keep only rows where 'text' contains 'github.com'
    filtered_df = df[df['text'].str.contains("github.com", na=False)]

    # export to a new parquet file
    return filtered_df


if __name__ == "__main__":
    extract_github_occurrences_df("dataset/github_occurrences.parquet")
