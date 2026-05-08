#!/usr/bin/env python3
"""
Collect up to 250k unique paper IDs from citation-network JSON files.

Behavior:
1) Recursively walks:
   /lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/network
2) For each file named: {id}_citation_network.json
   - parses {id} as the focal ID
   - loads JSON and reads json["edges"]
   - collects every node ID that is connected to {id} as either source or target
3) Aggregates into a set until it reaches 250,000 unique IDs, then stops.
4) Writes a JSON list of strings to:
   /home/jmooney/sciphi-prod/sensemaking/starting_indices.json
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

ROOT_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/network")
OUT_PATH = Path("/home/jmooney/sciphi-prod/sensemaking/starting_indices.json")
TARGET_SIZE = 250_000

FILENAME_RE = re.compile(r"^(\d+)_citation_network\.json$")


def safe_int_str(x: Any) -> Optional[str]:
    """
    Convert an ID-like value to a canonical string of digits if possible.
    Returns None if it cannot be interpreted as an integer.
    """
    if x is None:
        return None
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        s = x.strip()
        if s.isdigit():
            return s
        # Try parsing numeric strings like "123.0" (rare), or whitespace, etc.
        try:
            i = int(float(s))
            if str(i) == s or s.endswith(".0"):
                return str(i)
        except Exception:
            return None
    # Last resort: try int() directly
    try:
        return str(int(x))
    except Exception:
        return None


def iter_network_files(root: Path) -> Iterable[Path]:
    """
    Yield all files under `root` that match *_{id}_citation_network.json.
    """
    # os.walk tends to be fastest on large trees
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith("_citation_network.json"):
                yield Path(dirpath) / fn


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[warn] Failed to load JSON: {path} ({e})", file=sys.stderr)
        return None


def main() -> int:
    if not ROOT_DIR.exists():
        print(f"[error] Root directory not found: {ROOT_DIR}", file=sys.stderr)
        return 2

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    collected: Set[str] = set()
    processed_files = 0
    matched_files = 0

    for path in iter_network_files(ROOT_DIR):
        processed_files += 1

        m = FILENAME_RE.match(path.name)
        if not m:
            continue
        matched_files += 1

        focal_id = m.group(1)  # string of digits from filename

        data = load_json(path)
        if not isinstance(data, dict):
            continue

        edges = data.get("edges", [])
        if not isinstance(edges, list):
            continue

        # For each edge, if focal appears on one side, collect the other side.
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            src = safe_int_str(edge.get("source"))
            tgt = safe_int_str(edge.get("target"))
            if src is None or tgt is None:
                continue

            if src == focal_id and tgt != focal_id:
                collected.add(tgt)
            elif tgt == focal_id and src != focal_id:
                collected.add(src)

            if len(collected) >= TARGET_SIZE:
                break

        if len(collected) >= TARGET_SIZE:
            break

        # Occasional progress (every ~5k files that matched the pattern)
        if matched_files % 5000 == 0:
            print(f"[info] matched_files={matched_files} collected={len(collected)}", file=sys.stderr)

    # Write as a JSON list of strings, sorted numerically where possible for stability
    def sort_key(s: str) -> int:
        try:
            return int(s)
        except Exception:
            return 10**30

    out_list = sorted(collected, key=sort_key)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(out_list, f, indent=2)
        f.write("\n")

    print(
        f"[done] processed_files={processed_files} matched_files={matched_files} "
        f"collected={len(collected)} wrote={OUT_PATH}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
