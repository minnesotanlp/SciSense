#!/usr/bin/env python3
"""Compute embeddings and distance metrics for walk-sweep diversity outputs."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm

DEFAULT_BASE_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_walk_outputs")
DEFAULT_OUT_ROOT = DEFAULT_BASE_DIR / "analysis_cache" / "walk_embedding_metrics_v1"
DEFAULT_MODELS = ["Q303-I-None", "Q303-I-Both", "Q303-I-Infer", "Q303-I-Target"]

GEN_RE = re.compile(r"^generation_(\d+)_(infer|target)_sample(\d+)\.txt$")
GT_RE = re.compile(r"^ground_truth_(\d+)_(infer|target)\.txt$")


@dataclass
class FileMeta:
    file_type: str
    paper_id: int
    doc_type: str
    sample_num: int
    filename: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    p.add_argument("--model_filter", type=str, default=None)
    p.add_argument("--steps", type=str, default=None, help="Comma-separated walk step values")
    p.add_argument("--embedding_model", type=str, default="BAAI/bge-m3")
    p.add_argument("--max_tokens", type=int, default=7500)
    p.add_argument("--stride", type=int, default=3750)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--force_recompute", action="store_true")
    p.add_argument(
        "--allow_incomplete",
        action="store_true",
        help="Include steps whose run_manifest is not complete.",
    )
    p.add_argument(
        "--allow_inconsistency",
        action="store_true",
        help="Do not fail if sample/group consistency checks fail.",
    )
    return p.parse_args()


def parse_models(models_arg: str, model_filter: Optional[str]) -> List[str]:
    models = [m.strip() for m in models_arg.split(",") if m.strip()]
    if model_filter:
        models = [m for m in models if m == model_filter]
    if not models:
        raise ValueError("No models selected")
    return models


def parse_steps(steps_arg: Optional[str]) -> Optional[List[int]]:
    if not steps_arg:
        return None
    steps = [int(x.strip()) for x in steps_arg.split(",") if x.strip()]
    return sorted(set(steps))


def discover_completed_steps(base_dir: Path, model: str, require_complete: bool) -> List[int]:
    steps = []
    for step_dir in sorted(base_dir.glob("walk_steps_*")):
        try:
            step = int(step_dir.name.split("_")[-1])
        except Exception:
            continue
        mpath = step_dir / model / "run_manifest.json"
        if not mpath.exists():
            continue
        if require_complete:
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            if manifest.get("actual_generation_files") != manifest.get("expected_generation_files"):
                continue
        steps.append(step)
    return sorted(steps)


def parse_files(model_step_dir: Path) -> Tuple[List[Path], List[FileMeta]]:
    files: List[Path] = []
    metas: List[FileMeta] = []

    for fp in sorted(model_step_dir.glob("*.txt")):
        m = GEN_RE.match(fp.name)
        if m:
            files.append(fp)
            metas.append(
                FileMeta(
                    file_type="generation",
                    paper_id=int(m.group(1)),
                    doc_type=m.group(2),
                    sample_num=int(m.group(3)),
                    filename=fp.name,
                )
            )
            continue
        m = GT_RE.match(fp.name)
        if m:
            files.append(fp)
            metas.append(
                FileMeta(
                    file_type="ground_truth",
                    paper_id=int(m.group(1)),
                    doc_type=m.group(2),
                    sample_num=-1,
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


def compute_metrics(embeddings: np.ndarray, metas: List[FileMeta]) -> Dict:
    emb = unit_normalize(embeddings)

    gt_lookup: Dict[Tuple[int, str], int] = {}
    gen_groups: Dict[Tuple[int, str], List[int]] = {}

    for i, m in enumerate(metas):
        key = (m.paper_id, m.doc_type)
        if m.file_type == "ground_truth":
            gt_lookup[key] = i
        elif m.file_type == "generation":
            gen_groups.setdefault(key, []).append(i)

    within_by_type: Dict[str, List[float]] = {"infer": [], "target": []}
    truth_by_type: Dict[str, List[float]] = {"infer": [], "target": []}
    skipped_no_gt: Dict[str, int] = {"infer": 0, "target": 0}

    for (paper_id, doc_type), idxs in gen_groups.items():
        if len(idxs) >= 2:
            d = cosine_distances(emb[idxs])
            upper = d[np.triu_indices(len(idxs), k=1)]
            if upper.size > 0:
                within_by_type[doc_type].append(float(np.mean(upper)))

        gt_idx = gt_lookup.get((paper_id, doc_type))
        if gt_idx is None:
            skipped_no_gt[doc_type] += 1
            continue

        d_to_gt = cosine_distances(emb[idxs], emb[gt_idx:gt_idx + 1]).reshape(-1)
        if d_to_gt.size > 0:
            truth_by_type[doc_type].append(float(np.mean(d_to_gt)))

    def summarize(values: List[float]) -> Dict[str, float]:
        if not values:
            return {"mean": float("nan"), "n_groups": 0}
        return {"mean": float(np.mean(values)), "n_groups": len(values)}

    return {
        "within_group_mean": {
            "infer": summarize(within_by_type["infer"]),
            "target": summarize(within_by_type["target"]),
        },
        "to_truth_mean": {
            "infer": summarize(truth_by_type["infer"]),
            "target": summarize(truth_by_type["target"]),
        },
        "skipped_no_ground_truth": skipped_no_gt,
    }


def check_input_consistency(metas: List[FileMeta]) -> Dict:
    gen_samples: Dict[Tuple[int, str], set[int]] = {}
    gt_keys = set()

    for m in metas:
        key = (m.paper_id, m.doc_type)
        if m.file_type == "generation":
            gen_samples.setdefault(key, set()).add(m.sample_num)
        elif m.file_type == "ground_truth":
            gt_keys.add(key)

    bad_sample_groups = []
    missing_gt = []
    for key, samples in sorted(gen_samples.items()):
        if samples != {0, 1, 2, 3, 4}:
            bad_sample_groups.append(
                {
                    "paper_id": key[0],
                    "doc_type": key[1],
                    "samples_found": sorted(samples),
                }
            )
        if key not in gt_keys:
            missing_gt.append({"paper_id": key[0], "doc_type": key[1]})

    infer_ids = sorted({pid for (pid, dt) in gen_samples if dt == "infer"})
    target_ids = sorted({pid for (pid, dt) in gen_samples if dt == "target"})

    ok = (len(bad_sample_groups) == 0) and (len(missing_gt) == 0)
    return {
        "ok": ok,
        "bad_sample_groups": bad_sample_groups,
        "missing_ground_truth": missing_gt,
        "infer_ids": infer_ids,
        "target_ids": target_ids,
    }


def compare_step_id_sets(consistency_by_step: Dict[int, Dict]) -> Dict:
    steps = sorted(consistency_by_step)
    if not steps:
        return {"ok": False, "issues": ["No steps found"]}

    ref = consistency_by_step[steps[0]]
    ref_infer = ref["infer_ids"]
    ref_target = ref["target_ids"]
    issues = []
    for step in steps[1:]:
        c = consistency_by_step[step]
        if c["infer_ids"] != ref_infer:
            issues.append(f"infer id set mismatch at step {step}")
        if c["target_ids"] != ref_target:
            issues.append(f"target id set mismatch at step {step}")

    return {
        "ok": len(issues) == 0,
        "reference_step": steps[0],
        "reference_infer_count": len(ref_infer),
        "reference_target_count": len(ref_target),
        "issues": issues,
    }


def persist_step(
    out_step_dir: Path,
    embeddings: np.ndarray,
    metas: List[FileMeta],
    metrics: Dict,
    consistency: Dict,
    embed_model: str,
    max_tokens: int,
    stride: int,
) -> None:
    out_step_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_step_dir / "embeddings__bge-m3.npz",
        embeddings=embeddings,
        paper_ids=np.array([m.paper_id for m in metas]),
        doc_types=np.array([m.doc_type for m in metas]),
        file_types=np.array([m.file_type for m in metas]),
        sample_nums=np.array([m.sample_num for m in metas]),
        filenames=np.array([m.filename for m in metas]),
        embedding_model=np.array([embed_model]),
        max_tokens=np.array([max_tokens]),
        stride=np.array([stride]),
    )

    (out_step_dir / "metadata.json").write_text(
        json.dumps([asdict(m) for m in metas], indent=2), encoding="utf-8"
    )
    (out_step_dir / "distance_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (out_step_dir / "input_consistency.json").write_text(
        json.dumps(consistency, indent=2), encoding="utf-8"
    )


def latest_mtime(files: List[Path]) -> float:
    if not files:
        return 0.0
    return max(fp.stat().st_mtime for fp in files)


def cache_artifacts(out_step_dir: Path) -> Dict[str, Path]:
    return {
        "embeddings": out_step_dir / "embeddings__bge-m3.npz",
        "metrics": out_step_dir / "distance_metrics.json",
        "consistency": out_step_dir / "input_consistency.json",
        "metadata": out_step_dir / "metadata.json",
        "cache_meta": out_step_dir / "cache_meta.json",
    }


def write_cache_meta(
    out_step_dir: Path,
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
    (out_step_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def cache_decision(
    out_step_dir: Path,
    source_files: List[Path],
    embedding_model: str,
    max_tokens: int,
    stride: int,
) -> Dict[str, object]:
    artifacts = cache_artifacts(out_step_dir)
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


def main() -> None:
    args = parse_args()
    require_complete = not args.allow_incomplete
    fail_on_inconsistency = not args.allow_inconsistency
    models = parse_models(args.models, args.model_filter)
    requested_steps = parse_steps(args.steps)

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
        completed_steps = discover_completed_steps(args.base_dir, model_name, require_complete=require_complete)
        if requested_steps is not None:
            completed_steps = [s for s in completed_steps if s in requested_steps]

        if not completed_steps:
            print(f"[WARN] No completed steps found for {model_name}; skipping")
            continue

        model_out = args.out_root / model_name
        model_out.mkdir(parents=True, exist_ok=True)

        consistency_by_step: Dict[int, Dict] = {}
        model_index = {"steps": {}}

        for step in completed_steps:
            src_dir = args.base_dir / f"walk_steps_{step}" / model_name
            out_step_dir = model_out / f"walk_steps_{step}"
            metrics_json = out_step_dir / "distance_metrics.json"

            files, metas = parse_files(src_dir)
            if not files:
                print(f"[WARN] No parsed txt files for {src_dir}; skipping")
                continue

            consistency = check_input_consistency(metas)
            consistency_by_step[step] = consistency

            if fail_on_inconsistency and not consistency["ok"]:
                raise RuntimeError(
                    f"Input inconsistency at model={model_name}, step={step}: "
                    f"bad_sample_groups={len(consistency['bad_sample_groups'])}, "
                    f"missing_gt={len(consistency['missing_ground_truth'])}"
                )

            decision = cache_decision(
                out_step_dir=out_step_dir,
                source_files=files,
                embedding_model=args.embedding_model,
                max_tokens=args.max_tokens,
                stride=args.stride,
            )

            if (not args.force_recompute) and bool(decision["cache_usable"]):
                metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
                model_index["steps"][str(step)] = {
                    "source_dir": str(src_dir),
                    "cached": True,
                    "cache_decision_reason": decision["reason"],
                    "source_latest_mtime": decision["source_latest_mtime"],
                    "cache_oldest_mtime": decision["cache_oldest_mtime"],
                    "n_files": len(files),
                    "within_group_mean": metrics.get("within_group_mean", {}),
                    "to_truth_mean": metrics.get("to_truth_mean", {}),
                }
                print(f"[CACHE] model={model_name} step={step} reason={decision['reason']}")
                continue

            embeddings = []
            for fp in tqdm(files, desc=f"Embedding {model_name} step={step}"):
                text = fp.read_text(encoding="utf-8")
                embeddings.append(embed_text(text, model, max_tokens=args.max_tokens, stride=args.stride))
            emb_np = np.asarray(embeddings, dtype=np.float32)

            metrics = compute_metrics(emb_np, metas)
            persist_step(
                out_step_dir=out_step_dir,
                embeddings=emb_np,
                metas=metas,
                metrics=metrics,
                consistency=consistency,
                embed_model=args.embedding_model,
                max_tokens=args.max_tokens,
                stride=args.stride,
            )
            write_cache_meta(
                out_step_dir=out_step_dir,
                source_dir=src_dir,
                source_latest_mtime=latest_mtime(files),
                source_file_count=len(files),
                embedding_model=args.embedding_model,
                max_tokens=args.max_tokens,
                stride=args.stride,
            )

            model_index["steps"][str(step)] = {
                "source_dir": str(src_dir),
                "cached": False,
                "cache_decision_reason": "recomputed:" + ("force_recompute" if args.force_recompute else str(decision["reason"])),
                "source_latest_mtime": decision["source_latest_mtime"],
                "cache_oldest_mtime": decision["cache_oldest_mtime"],
                "n_files": len(files),
                "within_group_mean": metrics["within_group_mean"],
                "to_truth_mean": metrics["to_truth_mean"],
            }
            print(f"[DONE] model={model_name} step={step}")

        cross_step = compare_step_id_sets(consistency_by_step)
        (model_out / "cross_step_consistency.json").write_text(json.dumps(cross_step, indent=2), encoding="utf-8")

        if fail_on_inconsistency and not cross_step["ok"]:
            raise RuntimeError(f"Cross-step input inconsistency for model={model_name}: {cross_step['issues']}")

        model_index["cross_step_consistency"] = cross_step
        analysis_index["models"][model_name] = model_index

    (args.out_root / "analysis_index.json").write_text(json.dumps(analysis_index, indent=2), encoding="utf-8")
    print(f"Wrote analysis index: {args.out_root / 'analysis_index.json'}")


if __name__ == "__main__":
    main()
