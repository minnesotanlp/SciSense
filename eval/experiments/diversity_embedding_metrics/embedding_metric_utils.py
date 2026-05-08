#!/usr/bin/env python3
"""
Shared helpers for chunked embedding-based diversity metrics.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


GENERATION_RE = re.compile(r"^generation_(\d+)_(target|infer)_sample([0-4])\.txt$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def iter_q_directories(base_dir: Path, pattern: str = "Q*") -> List[Path]:
    return sorted(path for path in base_dir.iterdir() if path.is_dir() and fnmatch.fnmatch(path.name, pattern))


def parse_generation_filename(filename: str) -> Optional[Dict[str, object]]:
    match = GENERATION_RE.match(filename)
    if match is None:
        return None
    generation_id, kind, sample_index = match.groups()
    return {
        "generation_id": generation_id,
        "kind": kind,
        "sample_index": int(sample_index),
        "filename": filename,
    }


def discover_bundles(directory: Path) -> Tuple[Dict[Tuple[str, str], Dict[int, Path]], List[Dict[str, object]]]:
    bundles: Dict[Tuple[str, str], Dict[int, Path]] = defaultdict(dict)
    ignored: List[Dict[str, object]] = []

    for path in sorted(directory.glob("*.txt")):
        parsed = parse_generation_filename(path.name)
        if parsed is None:
            ignored.append({"directory": directory.name, "filename": path.name})
            continue
        key = (str(parsed["generation_id"]), str(parsed["kind"]))
        sample_index = int(parsed["sample_index"])
        bundles[key][sample_index] = path

    return bundles, ignored


def sorted_bundle_keys(bundles: Dict[Tuple[str, str], Dict[int, Path]]) -> List[Tuple[str, str]]:
    return sorted(bundles.keys())


def shard_items(items: Sequence[Tuple[str, str]], shard_index: int, num_shards: int) -> List[Tuple[str, str]]:
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")

    start = (len(items) * shard_index) // num_shards
    end = (len(items) * (shard_index + 1)) // num_shards
    return list(items[start:end])


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def sentence_split(text: str) -> List[str]:
    if not text.strip():
        return []
    text = text.replace("\r\n", "\n")
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    sentences: List[str] = []
    for paragraph in paragraphs:
        pieces = [piece.strip() for piece in SENTENCE_SPLIT_RE.split(paragraph) if piece.strip()]
        if pieces:
            sentences.extend(pieces)
        else:
            sentences.append(paragraph)
    return sentences


def token_count(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_long_text_by_tokens(text: str, tokenizer, max_tokens: int) -> List[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        chunks.append(tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip())
        start = end
    return [chunk for chunk in chunks if chunk]


def chunk_text_by_sentences(text: str, tokenizer, chunk_token_budget: int) -> List[Dict[str, object]]:
    sentences = sentence_split(text)
    if not sentences:
        return [{"text": "", "token_count": 0}]

    chunks: List[Dict[str, object]] = []
    current_sentences: List[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current_sentences, current_tokens
        if not current_sentences:
            return
        chunk_text = " ".join(current_sentences).strip()
        chunks.append({"text": chunk_text, "token_count": current_tokens})
        current_sentences = []
        current_tokens = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence_tokens = token_count(sentence, tokenizer)

        if sentence_tokens > chunk_token_budget:
            flush()
            for piece in split_long_text_by_tokens(sentence, tokenizer, chunk_token_budget):
                chunks.append({"text": piece, "token_count": token_count(piece, tokenizer)})
            continue

        if current_sentences and current_tokens + sentence_tokens > chunk_token_budget:
            flush()

        current_sentences.append(sentence)
        current_tokens += sentence_tokens

    flush()
    return chunks or [{"text": "", "token_count": 0}]


def validate_bundle(sample_map: Dict[int, Path]) -> bool:
    return sorted(sample_map.keys()) == [0, 1, 2, 3, 4]


def pair_indices(n_items: int) -> Iterator[Tuple[int, int]]:
    for i in range(n_items):
        for j in range(i + 1, n_items):
            yield i, j


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def safe_diversity(similarity: float) -> float:
    if math.isnan(similarity):
        return float("nan")
    return 1.0 - similarity


def write_jsonl(path: Path, records: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_float(value: float) -> str:
    if value != value:
        return "NA"
    return f"{value:.4f}"
