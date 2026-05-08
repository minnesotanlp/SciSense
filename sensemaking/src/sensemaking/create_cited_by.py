import json
import os
from typing import Dict, List
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from threading import Lock
import time
import argparse


def reorganize_filename(filename: str):
    # Extract x and y values
    stem = Path(filename).stem  # "file_x_y"
    _, x, y = stem.split("_")
    x = int(x)
    y = int(y)
    
    # Compute directory bucket
    bucket = y // 100
    remainder = y % 100
    
    # Build paths
    original_path = f"file_{x}_{bucket}/file_{x}_{y}.json"
    new_path      = f"file_{x}_{bucket}/file_{x}_{remainder}.json"
    
    return original_path, new_path


def _load_paper_hash_table(hash_path: str = "/space2/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json") -> Dict[int, str]:
    with open(hash_path, "r") as handle:
        hash_table: Dict[int, str] = json.load(handle)
        
    if not hash_table:
        raise ValueError(f"Loaded empty hash table from {hash_path}")
    
    return hash_table


def get_y(filename: str) -> str:
    return filename.rsplit('_', 1)[1].split('.')[0]


def read_file_data(loc:str, toplevel_path: str = "/space2") -> Dict:
    file_location = os.path.join(toplevel_path, os.path.split(loc)[0][1:])
    possible_locations = reorganize_filename(os.path.split(loc)[1])

    file_location1 = os.path.join(file_location, possible_locations[0])
    file_location2 = os.path.join(file_location, possible_locations[1])

    if os.path.exists(file_location1):
        final_path = file_location1
    elif os.path.exists(file_location2):
        final_path = file_location2
    else:
        raise FileNotFoundError(f"Neither {file_location1} nor {file_location2} exist.")
    
    data = json.load(open(final_path, "r"))
    
    return data


def get_cited_papers(data):
    paper_ids = []
    bibentry = data.get('content', {}).get('annotations', {}).get('bibentry', None)
    if bibentry is None:
        return paper_ids
    if isinstance(bibentry, str):
        bibentry = json.loads(bibentry)
    for item in bibentry:
        matched_paper_id = item.get('attributes', {}).get("matched_paper_id", None)
        if matched_paper_id is not None:
            paper_ids.append(str(matched_paper_id))
    return paper_ids


def review_all_papers(hash_table, n_threads=8, status_interval=10):
    cited_by_map = defaultdict(list)
    citations_array = []
    lock = Lock()

    total = len(hash_table)
    start_time = time.time()
    last_print = start_time

    def progress_status(idx):
        done = idx + 1
        pct = 100 * done / total
        elapsed = time.time() - start_time
        rate = done / elapsed
        remaining = (total - done) / rate if rate > 0 else float("inf")

        print(f"[{pct:6.2f}%] {done:,}/{total:,} "
              f"Elapsed: {elapsed/60:5.1f}m "
              f"ETA: {remaining/60:5.1f}m "
              f"Rate: {rate:,.0f} it/s")

    def process_one(id, loc, idx):
        nonlocal last_print
        try:
            data = read_file_data(loc)
            cited_papers = get_cited_papers(data)

            with lock:
                for cited_id in cited_papers:
                    citations_array.append((cited_id, str(id)))
                    cited_by_map[cited_id] = []

                # Periodic status (every status_interval seconds)
                now = time.time()
                if now - last_print >= status_interval:
                    progress_status(idx)
                    last_print = now

        except Exception as e:
            print(f"{id}: {e}")

    # Worker submission
    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        for idx, (id, loc) in enumerate(hash_table.items()):
            executor.submit(process_one, id, loc, idx)

    print("Merging results...")
    for cited_id, citing_id in tqdm(citations_array, desc="Assembling"):
        cited_by_map[cited_id].append(citing_id)

    return dict(cited_by_map)

def output_hash_table(cited_by_map: Dict[str, List[str]], output_path: str = "/space2/sciphi-project/data/dataset/hash_tables/cited_by_map.json"):
    with open(output_path, "w") as f:
        json.dump(cited_by_map, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process citations with multithreading.")
    parser.add_argument("--threads", "-t", type=int, default=256,
                        help="Number of worker threads (default: 256)")
    args = parser.parse_args()

    hash_table = _load_paper_hash_table()
    cited_by_map = review_all_papers(hash_table, n_threads=args.threads)

    output_hash_table(cited_by_map)

    # for idx in [20, 51, 56, 76, 109, 113, 115, 129]:
    #     id, loc = list(hash_table.items())[idx]
    #     data = read_file_data(loc)
    #     print(f"Processing paper ID: {id}")
    #     cited_papers = get_cited_papers(data)
    #     print(f"Cited papers: {cited_papers}")
