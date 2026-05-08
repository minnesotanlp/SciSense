#!/usr/bin/env python3
"""Compute embedding diversity metrics for random-S2ORC outputs."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm

DEFAULT_BASE_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_random_s2orc_outputs")
DEFAULT_OUT_ROOT = DEFAULT_BASE_DIR / "analysis_cache" / "random_s2orc_embedding_metrics_v1"
DEFAULT_MODELS = ["Q303-I-None", "Q303-I-Both", "Q303-I-Infer", "Q303-I-Target"]

GEN_RE = re.compile(r"^generation_(\d+)_(infer|target)_sample(\d+)\.txt$")


@dataclass
class FileMeta:
    file_type: str
    group_id: int
    doc_type: str
    sample_num: int
    filename: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    p.add_argument("--model_filter", type=str, default=None)
    p.add_argument("--embedding_model", type=str, default="BAAI/bge-m3")
    p.add_argument("--max_tokens", type=int, default=7500)
    p.add_argument("--stride", type=int, default=3750)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--force_recompute", action="store_true")
    p.add_argument("--allow_inconsistency", action="store_true")
    return p.parse_args()


def parse_models(models_arg: str, model_filter: Optional[str]) -> List[str]:
    models = [m.strip() for m in models_arg.split(",") if m.strip()]
    if model_filter:
        models = [m for m in models if m == model_filter]
    if not models:
        raise ValueError("No models selected")
    return models


def parse_files(model_dir: Path) -> Tuple[List[Path], List[FileMeta]]:
    files: List[Path] = []
    metas: List[FileMeta] = []

    for fp in sorted(model_dir.glob("generation_*.txt")):
        match = GEN_RE.match(fp.name)
        if not match:
            continue
        files.append(fp)
        metas.append(
            FileMeta(
                file_type="generation",
                group_id=int(match.group(1)),
                doc_type=match.group(2),
                sample_num=int(match.group(3)),
                filename=fp.name,
            )
        )

    return files, metas


def chunk_text(text: str, model: SentenceTransformer, max_tokens: int, stride: int) -> List[str]:
    tokenizer = model.tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(tokenizer.decode(tokens[start:end], skip_special_tokens=True))
        if end >= len(tokens):
            break
        start += stride
    return chunks


def embed_text(text: str, model: SentenceTransformer, max_tokens: int, stride: int) -> np.ndarray:
    chunks = chunk_text(text, model, max_tokens=max_tokens, stride=stride)
    if len(chunks) == 1:
        return np.asarray(model.encode(chunks[0], show_progress_bar=False), dtype=np.float32)
    embs = np.asarray(model.encode(chunks, show_progress_bar=False), dtype=np.float32)
    return np.mean(embs, axis=0)


def unit_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-10, None)


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "n_groups": 0}
    return {"mean": float(np.mean(values)), "n_groups": len(values)}


def compute_metrics(embeddings: np.ndarray, metas: List[FileMeta]) -> Dict:
    emb = unit_normalize(embeddings)
    grouped: Dict[Tuple[int, str], List[int]] = {}
    for idx, meta in enumerate(metas):
        grouped.setdefault((meta.group_id, meta.doc_type), []).append(idx)

    within_by_type: Dict[str, List[float]] = {"infer": [], "target": []}
    overall: List[float] = []
    for (_group_id, doc_type), idxs in grouped.items():
        if len(idxs) < 2:
            continue
        dists = cosine_distances(emb[idxs])
        upper = dists[np.triu_indices(len(idxs), k=1)]
        if upper.size == 0:
            continue
        mean_dist = float(np.mean(upper))
        within_by_type[doc_type].append(mean_dist)
        overall.append(mean_dist)

    return {
        "within_group_mean": {
            "infer": summarize(within_by_type["infer"]),
            "target": summarize(within_by_type["target"]),
            "overall": summarize(overall),
        },
        "n_files_embedded": len(metas),
    }


def check_input_consistency(metas: List[FileMeta], expected_groups: Dict[str, int], expected_samples: int) -> Dict:
    grouped: Dict[Tuple[int, str], set[int]] = {}
    groups_by_type: Dict[str, set[int]] = {"infer": set(), "target": set()}
    bad_sample_groups = []

    for meta in metas:
        key = (meta.group_id, meta.doc_type)
        grouped.setdefault(key, set()).add(meta.sample_num)
        groups_by_type[meta.doc_type].add(meta.group_id)

    for (group_id, doc_type), samples in sorted(grouped.items()):
        expected = set(range(expected_samples))
        if samples != expected:
            bad_sample_groups.append(
                {"group_id": group_id, "doc_type": doc_type, "samples_found": sorted(samples)}
            )

    wrong_group_counts = []
    for doc_type, expected_count in expected_groups.items():
        actual_count = len(groups_by_type[doc_type])
        if actual_count != expected_count:
            wrong_group_counts.append(
                {"doc_type": doc_type, "expected_groups": expected_count, "actual_groups": actual_count}
            )

    return {
        "ok": not bad_sample_groups and not wrong_group_counts,
        "bad_sample_groups": bad_sample_groups,
        "wrong_group_counts": wrong_group_counts,
        "groups_by_type": {k: sorted(v) for k, v in groups_by_type.items()},
        "expected_samples_per_group": expected_samples,
    }


def persist_model(
    out_dir: Path,
    embeddings: np.ndarray,
    metas: List[FileMeta],
    metrics: Dict,
    consistency: Dict,
    bucket_consistency: Dict,
    embed_model: str,
    max_tokens: int,
    stride: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "embeddings__bge-m3.npz",
        embeddings=embeddings,
        group_ids=np.array([m.group_id for m in metas]),
        doc_types=np.array([m.doc_type for m in metas]),
        file_types=np.array([m.file_type for m in metas]),
        sample_nums=np.array([m.sample_num for m in metas]),
        filenames=np.array([m.filename for m in metas]),
        embedding_model=np.array([embed_model]),
        max_tokens=np.array([max_tokens]),
        stride=np.array([stride]),
    )
    (out_dir / "metadata.json").write_text(json.dumps([asdict(m) for m in metas], indent=2), encoding="utf-8")
    (out_dir / "distance_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "input_consistency.json").write_text(json.dumps(consistency, indent=2), encoding="utf-8")
    (out_dir / "bucket_consistency.json").write_text(json.dumps(bucket_consistency, indent=2), encoding="utf-8")


def latest_mtime(files: List[Path]) -> float:
    if not files:
        return 0.0
    return max(fp.stat().st_mtime for fp in files)


def cache_artifacts(out_dir: Path) -> Dict[str, Path]:
    return {
        "embeddings": out_dir / "embeddings__bge-m3.npz",
        "metrics": out_dir / "distance_metrics.json",
        "consistency": out_dir / "input_consistency.json",
        "bucket_consistency": out_dir / "bucket_consistency.json",
        "metadata": out_dir / "metadata.json",
        "cache_meta": out_dir / "cache_meta.json",
    }


def write_cache_meta(
    out_dir: Path,
    source_dir: Path,
    source_latest_mtime: float,
    source_file_count: int,
    embedding_model: str,
    max_tokens: int,
    stride: int,
) -> None:
    meta = {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": embedding_model,
        "max_tokens": max_tokens,
        "stride": stride,
        "source_dir": str(source_dir),
        "source_latest_mtime_at_compute": source_latest_mtime,
        "source_file_count": source_file_count,
    }
    (out_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def cache_decision(
    out_dir: Path,
    source_files: List[Path],
    embedding_model: str,
    max_tokens: int,
    stride: int,
) -> Dict[str, object]:
    artifacts = cache_artifacts(out_dir)
    missing = [name for name, path in artifacts.items() if not path.exists()]
    source_latest = latest_mtime(source_files)

    if missing:
        return {
            "cache_usable": False,
            "reason": f"missing_artifacts:{','.join(missing)}",
            "source_latest_mtime": source_latest,
            "cache_oldest_mtime": None,
        }

    try:
        meta = json.loads(artifacts["cache_meta"].read_text(encoding="utf-8"))
    except Exception:
        return {
            "cache_usable": False,
            "reason": "invalid_cache_meta",
            "source_latest_mtime": source_latest,
            "cache_oldest_mtime": None,
        }

    if meta.get("embedding_model") != embedding_model:
        return {
            "cache_usable": False,
            "reason": "param_mismatch:embedding_model",
            "source_latest_mtime": source_latest,
            "cache_oldest_mtime": None,
        }
    if int(meta.get("max_tokens", -1)) != int(max_tokens):
        return {
            "cache_usable": False,
            "reason": "param_mismatch:max_tokens",
            "source_latest_mtime": source_latest,
            "cache_oldest_mtime": None,
        }
    if int(meta.get("stride", -1)) != int(stride):
        return {
            "cache_usable": False,
            "reason": "param_mismatch:stride",
            "source_latest_mtime": source_latest,
            "cache_oldest_mtime": None,
        }

    cache_oldest = min(path.stat().st_mtime for path in artifacts.values())
    if cache_oldest < source_latest:
        return {
            "cache_usable": False,
            "reason": "source_newer_than_cache",
            "source_latest_mtime": source_latest,
            "cache_oldest_mtime": cache_oldest,
        }

    return {
        "cache_usable": True,
        "reason": "fresh_and_matching",
        "source_latest_mtime": source_latest,
        "cache_oldest_mtime": cache_oldest,
    }


def load_manifest(model_dir: Path) -> Dict:
    manifest_path = model_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    fail_on_inconsistency = not args.allow_inconsistency
    models = parse_models(args.models, args.model_filter)

    args.out_root.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(args.embedding_model, trust_remote_code=args.trust_remote_code)
    model.max_seq_length = max(args.max_tokens, int(getattr(model, "max_seq_length", args.max_tokens)))

    analysis_index = {
        "embedding_model": args.embedding_model,
        "max_tokens": args.max_tokens,
        "stride": args.stride,
        "base_dir": str(args.base_dir),
        "models": {},
    }

    for model_name in models:
        src_dir = args.base_dir / model_name
        if not src_dir.exists():
            print(f"[WARN] Missing source dir for {model_name}; skipping")
            continue

        try:
            manifest = load_manifest(src_dir)
        except Exception as e:
            print(f"[WARN] Could not load manifest for {model_name}: {e}")
            continue

        if manifest.get("actual_generation_files") != manifest.get("expected_generation_files"):
            print(f"[WARN] Incomplete generation run for {model_name}; skipping")
            continue

        files, metas = parse_files(src_dir)
        if not files:
            print(f"[WARN] No parsed generation files for {model_name}; skipping")
            continue

        expected_groups = {
            bucket: int(manifest["datasets"].get(bucket, {}).get("selected_instances", 0))
            for bucket in ("infer", "target")
        }
        expected_samples = int(manifest.get("num_samples_per_input", 5))
        consistency = check_input_consistency(metas, expected_groups, expected_samples)
        bucket_consistency = {
            "ok": consistency["ok"],
            "expected_groups": expected_groups,
            "expected_samples_per_group": expected_samples,
            "actual_groups": {bucket: len(consistency["groups_by_type"][bucket]) for bucket in ("infer", "target")},
        }

        if fail_on_inconsistency and not consistency["ok"]:
            raise RuntimeError(
                f"Input inconsistency for model={model_name}: "
                f"bad_sample_groups={len(consistency['bad_sample_groups'])}, "
                f"wrong_group_counts={len(consistency['wrong_group_counts'])}"
            )

        model_out = args.out_root / model_name
        decision = cache_decision(
            out_dir=model_out,
            source_files=files,
            embedding_model=args.embedding_model,
            max_tokens=args.max_tokens,
            stride=args.stride,
        )

        metrics_json = model_out / "distance_metrics.json"
        if (not args.force_recompute) and bool(decision["cache_usable"]):
            metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
            analysis_index["models"][model_name] = {
                "source_dir": str(src_dir),
                "cached": True,
                "cache_decision_reason": decision["reason"],
                "source_latest_mtime": decision["source_latest_mtime"],
                "cache_oldest_mtime": decision["cache_oldest_mtime"],
                "n_files": len(files),
                "within_group_mean": metrics.get("within_group_mean", {}),
            }
            print(f"[CACHE] model={model_name} reason={decision['reason']}")
            continue

        embeddings = []
        for fp in tqdm(files, desc=f"Embedding {model_name}"):
            text = fp.read_text(encoding="utf-8")
            embeddings.append(embed_text(text, model, max_tokens=args.max_tokens, stride=args.stride))
        emb_np = np.asarray(embeddings, dtype=np.float32)

        metrics = compute_metrics(emb_np, metas)
        persist_model(
            out_dir=model_out,
            embeddings=emb_np,
            metas=metas,
            metrics=metrics,
            consistency=consistency,
            bucket_consistency=bucket_consistency,
            embed_model=args.embedding_model,
            max_tokens=args.max_tokens,
            stride=args.stride,
        )
        write_cache_meta(
            out_dir=model_out,
            source_dir=src_dir,
            source_latest_mtime=latest_mtime(files),
            source_file_count=len(files),
            embedding_model=args.embedding_model,
            max_tokens=args.max_tokens,
            stride=args.stride,
        )

        analysis_index["models"][model_name] = {
            "source_dir": str(src_dir),
            "cached": False,
            "cache_decision_reason": "recomputed:" + ("force_recompute" if args.force_recompute else str(decision["reason"])),
            "source_latest_mtime": decision["source_latest_mtime"],
            "cache_oldest_mtime": decision["cache_oldest_mtime"],
            "n_files": len(files),
            "within_group_mean": metrics["within_group_mean"],
        }
        print(f"[DONE] model={model_name}")

    (args.out_root / "analysis_index.json").write_text(json.dumps(analysis_index, indent=2), encoding="utf-8")
    print(f"Wrote analysis index: {args.out_root / 'analysis_index.json'}")


if __name__ == "__main__":
    main()
