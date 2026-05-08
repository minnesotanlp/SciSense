import os
import json
import re
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ─── Setup ──────────────────────────────────────────────────────────────────
root_dir = Path("/sciphi-project/data/s2_data/s2orc/")
url_pattern = re.compile(r'\b(?:https?://|ftp://|www\.)[^\s<>()\[\]]+', re.IGNORECASE)

def extract_urls(text: str):
    matches = url_pattern.findall(text or "")
    return [u.rstrip('.,;:!?)\'"').removeprefix("http://").removeprefix("https://") for u in matches]

def extract_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        return domain[4:] if domain.startswith("www.") else domain
    except Exception:
        return ""

# ─── Per-directory Worker ───────────────────────────────────────────────────
def process_directory(dir_path: Path) -> tuple[Counter, Counter]:
    local_url_counter = Counter()
    local_domain_counter = Counter()

    for fname in os.listdir(dir_path):
        if not fname.endswith(".json"):
            continue
        fpath = dir_path / fname
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.loads(f.readline())
                text = data.get("content", dict()).get("text","")
                urls = extract_urls(text)
                local_url_counter.update(urls)
                local_domain_counter.update(map(extract_domain, urls))
        except Exception as e:
            print(f"[ERROR] {fpath}: {e}")

    return local_url_counter, local_domain_counter

# ─── Main Thread Executor ───────────────────────────────────────────────────
def main():
    all_url_counter = Counter()
    all_domain_counter = Counter()

    subdirs = [d for d in root_dir.iterdir() if d.is_dir()]

    with ThreadPoolExecutor(max_workers=64) as executor:
        futures = {executor.submit(process_directory, d): d for d in subdirs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Merging results"):
            try:
                url_c, domain_c = future.result()
                all_url_counter.update(url_c)
                all_domain_counter.update(domain_c)
            except Exception as e:
                print(f"[THREAD ERROR] {e}")

    # Clean known junk entries
    for bad in ["http://www", "https://www", ""]:
        all_url_counter.pop(bad, None)
        all_domain_counter.pop(bad, None)
        all_domain_counter.pop("www", None)

    # Save
    with open("s2orc_url_counts.txt", "w", encoding="utf-8") as f:
        for url, count in all_url_counter.most_common():
            f.write(f"{count}\t{url}\n")
    print("URL counts saved to url_counts.txt")

    with open("s2orc_domain_counts.txt", "w", encoding="utf-8") as f:
        for domain, count in all_domain_counter.most_common():
            f.write(f"{count}\t{domain}\n")
    print("Domain counts saved to domain_counts.txt")

if __name__ == "__main__":
    main()
