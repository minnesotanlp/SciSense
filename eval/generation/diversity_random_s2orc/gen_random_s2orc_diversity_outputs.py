#!/usr/bin/env python3
"""Generate diversity-eval outputs from purely random S2ORC papers."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

sys.path.insert(0, "/home/jmooney/sciphi-prod/sensemaking/src")
from sensemaking.data_formatter import S2orcReader

NUM_SAMPLES_PER_INPUT = 5
NUM_INSTANCES_PER_BUCKET = 25
PAPERS_PER_PROMPT = 5
RANDOM_SEED = 42
MIN_PAPER_CHARS = 2000
DEFAULT_CHARACTER_BUDGET = 60_000
BASE_OUTPUT_ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_random_s2orc_outputs")
HASH_MAP_PATH = Path("/lustre/fs0/scratch/jmooney/sciphi-data/hash_tables/s2orc_to_file.json")


model_mapping = {
    0: ("Q4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    1: ("Q303-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    2: ("G4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/config.yaml"),
    3: ("G27-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/config.yaml"),
    4: ("Q4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    5: ("Q303-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    6: ("G4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=True/config.yaml"),
    7: ("G27-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/config.yaml"),
    8: ("Q4-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=True/config.yaml"),
    9: ("Q32-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=True/config.yaml"),
    10: ("Q4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=False/config.yaml"),
    11: ("Q303-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=False/config.yaml"),
    12: ("G4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=False/config.yaml"),
    13: ("G27-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=False/config.yaml"),
    14: ("Q4-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=False/config.yaml"),
    15: ("Q32-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=False/config.yaml"),
    16: ("Q4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=False_scan_target=True/config.yaml"),
    17: ("Q303-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=False_scan_target=True/config.yaml"),
    18: ("G4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/config.yaml"),
    19: ("G27-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=False_scan_target=True/config.yaml"),
    20: ("Q4-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=False_scan_target=True/config.yaml"),
    21: ("Q32-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=False_scan_target=True/config.yaml"),
}

BUCKETS: Tuple[Tuple[str, bool], ...] = (("infer", True), ("target", False))


@dataclass
class PromptGroup:
    group_id: int
    bucket: str
    is_inferred: bool
    paper_ids: List[str]
    prompt_text: str


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def apply_chat_template(tokenizer, prompt_text: str) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def get_paths(model_idx: int, output_root: Path, create_out_dir: bool = True) -> Tuple[Path, Path, Path]:
    if model_idx not in model_mapping:
        raise ValueError(f"Invalid model_idx {model_idx}. Must be one of {list(model_mapping.keys())}.")

    model_name, config_path = model_mapping[model_idx]
    model_path = Path("/lustre/fs0/scratch/shared/final_model_checkpoints") / model_name
    out_dir = output_root / model_name
    if create_out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    return model_path, Path(config_path), out_dir


def format_prompt(
    paper_ids: Sequence[str],
    paper_texts: Sequence[str],
    is_inferred: bool,
    character_budget: int,
) -> str:
    prompt_parts = [
        "Given the list of cited papers below, create a very specific research plan that builds on these works and can be executed effectively."
    ]
    if not is_inferred:
        prompt_parts.append("Output a research plan which contains implementation detail and practical steps.")

    prompt_length = sum(len(part) for part in prompt_parts)
    available_chars = max(0, character_budget - prompt_length - 100)
    chars_per_paper = available_chars // max(1, len(paper_ids))

    for i, (paper_id, raw_text) in enumerate(zip(paper_ids, paper_texts)):
        candidate = raw_text[:chars_per_paper] if chars_per_paper > 0 else ""
        newline_idx = candidate.rfind("\n")
        if newline_idx > 0:
            candidate = candidate[:newline_idx]
        prompt_parts.append(f"Cited Paper {i} [[{paper_id}]] (truncated to ~{chars_per_paper} characters):")
        prompt_parts.append(candidate)
        prompt_parts.append("")

    prompt_parts.append("Inferred Research Plan:" if is_inferred else "Target Research Plan:")
    return "\n".join(prompt_parts) + "\n"


class RandomS2orcPromptBuilder:
    def __init__(
        self,
        hash_map_path: Path,
        seed: int,
        min_paper_chars: int,
        character_budget: int,
        papers_per_prompt: int,
    ) -> None:
        self.hash_map_path = hash_map_path
        self.seed = seed
        self.min_paper_chars = min_paper_chars
        self.character_budget = character_budget
        self.papers_per_prompt = papers_per_prompt

        print("Loading s2orc mapping (this may take a moment)...")
        with open(hash_map_path, "r", encoding="utf-8") as f:
            self.s2orc_to_filename: Dict[str, str] = json.load(f)
        self.all_paper_ids = list(self.s2orc_to_filename.keys())
        self._paper_cache: Dict[str, Optional[str]] = {}

    def _load_paper_text(self, paper_id: str) -> Optional[str]:
        if paper_id not in self._paper_cache:
            try:
                original_loc = self.s2orc_to_filename.get(paper_id)
                if original_loc is None:
                    self._paper_cache[paper_id] = None
                else:
                    data = S2orcReader.read_file_data(original_loc, True)
                    text = data.get("content", {}).get("text", "")
                    text = text.strip() if isinstance(text, str) else ""
                    self._paper_cache[paper_id] = text or None
            except Exception:
                self._paper_cache[paper_id] = None
        return self._paper_cache[paper_id]

    def sample_prompt_groups(
        self,
        num_instances_per_bucket: int,
    ) -> Tuple[Dict[str, List[PromptGroup]], Dict[str, int]]:
        total_groups = num_instances_per_bucket * len(BUCKETS)
        required_papers = total_groups * self.papers_per_prompt
        if len(self.all_paper_ids) < required_papers:
            raise RuntimeError(
                f"Not enough S2ORC ids in hash map for requested run: need {required_papers}, have {len(self.all_paper_ids)}."
            )

        sampler_rng = random.Random(self.seed)
        shuffled_ids = self.all_paper_ids[:]
        sampler_rng.shuffle(shuffled_ids)

        selected: List[Tuple[str, str]] = []
        rejected = 0
        attempts = 0
        for paper_id in shuffled_ids:
            attempts += 1
            text = self._load_paper_text(paper_id)
            if text is None or len(text) < self.min_paper_chars:
                rejected += 1
                continue
            selected.append((paper_id, text))
            if len(selected) >= required_papers:
                break

        if len(selected) < required_papers:
            raise RuntimeError(
                f"Unable to gather enough valid random S2ORC papers: need {required_papers}, got {len(selected)}."
            )

        groups_by_bucket: Dict[str, List[PromptGroup]] = {}
        offset = 0
        for bucket, is_inferred in BUCKETS:
            bucket_groups: List[PromptGroup] = []
            for group_id in range(num_instances_per_bucket):
                chunk = selected[offset:offset + self.papers_per_prompt]
                offset += self.papers_per_prompt
                paper_ids = [paper_id for paper_id, _ in chunk]
                paper_texts = [text for _, text in chunk]
                prompt_text = format_prompt(
                    paper_ids=paper_ids,
                    paper_texts=paper_texts,
                    is_inferred=is_inferred,
                    character_budget=self.character_budget,
                )
                bucket_groups.append(
                    PromptGroup(
                        group_id=group_id,
                        bucket=bucket,
                        is_inferred=is_inferred,
                        paper_ids=paper_ids,
                        prompt_text=prompt_text,
                    )
                )
            groups_by_bucket[bucket] = bucket_groups

        stats = {
            "attempted_ids": attempts,
            "valid_ids": len(selected),
            "rejected_ids": rejected,
            "required_valid_ids": required_papers,
            "hash_map_size": len(self.all_paper_ids),
        }
        return groups_by_bucket, stats


def run_preflight(
    model_idx: int,
    model_path: Path,
    config_path: Path,
    hash_map_path: Path,
    prompt_builder: RandomS2orcPromptBuilder,
    num_instances_per_bucket: int,
) -> dict:
    errors: List[str] = []
    warnings: List[str] = []
    info = {
        "model_idx": model_idx,
        "model_name": model_mapping[model_idx][0] if model_idx in model_mapping else None,
        "model_path": str(model_path),
        "config_path": str(config_path),
        "hash_map_path": str(hash_map_path),
        "num_instances_per_bucket": num_instances_per_bucket,
        "papers_per_prompt": prompt_builder.papers_per_prompt,
        "min_paper_chars": prompt_builder.min_paper_chars,
        "character_budget": prompt_builder.character_budget,
    }

    if model_idx not in model_mapping:
        errors.append(f"Invalid model_idx: {model_idx}")
    if not model_path.exists():
        errors.append(f"Missing model checkpoint path: {model_path}")
    if not hash_map_path.exists():
        errors.append(f"Missing S2ORC hash map: {hash_map_path}")
    if not config_path.exists():
        warnings.append(f"Missing config file (will use checkpoint fallback): {config_path}")
        info["config_mode"] = "checkpoint_fallback"

    cfg = None
    if config_path.exists():
        try:
            cfg = load_yaml(config_path)
        except Exception as e:
            warnings.append(f"Failed to parse config YAML (will use checkpoint fallback) {config_path}: {e}")
    if cfg is not None:
        info["config_mode"] = "from_yaml"
        if "model" not in cfg or "model_name" not in cfg["model"]:
            warnings.append("Config missing required key: model.model_name (using checkpoint fallback tokenizer)")
    if "config_mode" not in info:
        info["config_mode"] = "checkpoint_fallback"

    try:
        _groups_by_bucket, selection_stats = prompt_builder.sample_prompt_groups(num_instances_per_bucket)
        info["selection_feasibility"] = selection_stats
    except Exception as e:
        errors.append(str(e))

    if errors:
        raise RuntimeError("Preflight failed:\n- " + "\n- ".join(errors))

    info["warnings"] = warnings
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_idx", type=int, required=True)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--num_instances_per_bucket", type=int, default=NUM_INSTANCES_PER_BUCKET)
    parser.add_argument("--num_samples_per_input", type=int, default=NUM_SAMPLES_PER_INPUT)
    parser.add_argument("--papers_per_prompt", type=int, default=PAPERS_PER_PROMPT)
    parser.add_argument("--min_paper_chars", type=int, default=MIN_PAPER_CHARS)
    parser.add_argument("--character_budget", type=int, default=DEFAULT_CHARACTER_BUDGET)
    parser.add_argument("--output_root", type=Path, default=BASE_OUTPUT_ROOT)
    parser.add_argument("--hash_map_path", type=Path, default=HASH_MAP_PATH)
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--verify_expected_count", action="store_true")
    args = parser.parse_args()

    model_path, config_path, out_dir = get_paths(
        args.model_idx, args.output_root, create_out_dir=not args.validate_only
    )
    prompt_builder = RandomS2orcPromptBuilder(
        hash_map_path=args.hash_map_path,
        seed=args.seed,
        min_paper_chars=args.min_paper_chars,
        character_budget=args.character_budget,
        papers_per_prompt=args.papers_per_prompt,
    )

    preflight = run_preflight(
        model_idx=args.model_idx,
        model_path=model_path,
        config_path=config_path,
        hash_map_path=args.hash_map_path,
        prompt_builder=prompt_builder,
        num_instances_per_bucket=args.num_instances_per_bucket,
    )
    print("Preflight checks passed.")
    if preflight.get("warnings"):
        print("Preflight warnings:")
        for warning in preflight["warnings"]:
            print(f"  - {warning}")
    print(json.dumps(preflight, indent=2))

    if args.validate_only:
        print("Validation-only mode enabled; exiting before generation.")
        return

    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.llm_engine import LLMEngine
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception:
        from vllm import EngineArgs

    cfg = {}
    if config_path.exists():
        try:
            cfg = load_yaml(config_path) or {}
        except Exception:
            cfg = {}
    tokenizer_name = cfg.get("model", {}).get("model_name", str(model_path))

    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=1024 * 8,
    )

    engine_args = EngineArgs(
        model=str(model_path),
        tokenizer=tokenizer_name,
        trust_remote_code=True,
        tensor_parallel_size=8,
        gpu_memory_utilization=0.95,
        max_model_len=1024 * 32,
    )

    print("Initializing vLLM LLMEngine...")
    engine = LLMEngine.from_engine_args(engine_args)

    groups_by_bucket, selection_stats = prompt_builder.sample_prompt_groups(args.num_instances_per_bucket)
    model_name = model_mapping[args.model_idx][0]
    expected_generation_files = args.num_instances_per_bucket * len(BUCKETS) * args.num_samples_per_input

    run_manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_idx": args.model_idx,
        "model_name": model_name,
        "seed": args.seed,
        "num_instances_per_bucket": args.num_instances_per_bucket,
        "num_samples_per_input": args.num_samples_per_input,
        "papers_per_prompt": args.papers_per_prompt,
        "min_paper_chars": args.min_paper_chars,
        "character_budget": args.character_budget,
        "expected_generation_files": expected_generation_files,
        "actual_generation_files": 0,
        "expected_input_files": args.num_instances_per_bucket * len(BUCKETS),
        "selection_stats": selection_stats,
        "datasets": {},
    }

    for bucket, _is_inferred in BUCKETS:
        bucket_groups = groups_by_bucket[bucket]
        run_manifest["datasets"][bucket] = {
            "selected_instances": len(bucket_groups),
            "expected_generation_files": len(bucket_groups) * args.num_samples_per_input,
            "actual_generation_files": 0,
            "groups": [
                {
                    "group_id": group.group_id,
                    "paper_ids": group.paper_ids,
                }
                for group in bucket_groups
            ],
        }
        for group in bucket_groups:
            save_text(out_dir / f"input_{group.group_id}_{bucket}.txt", group.prompt_text)

    max_inflight = 64
    all_requests = []
    for bucket, _is_inferred in BUCKETS:
        for group in groups_by_bucket[bucket]:
            formatted_prompt = apply_chat_template(tokenizer, group.prompt_text)
            for sample_idx in range(args.num_samples_per_input):
                req_id = f"{bucket}_{group.group_id}_sample{sample_idx}"
                all_requests.append(
                    {
                        "req_id": req_id,
                        "group_id": group.group_id,
                        "bucket": bucket,
                        "sample_idx": sample_idx,
                        "prompt": formatted_prompt,
                    }
                )

    print(f"Total requests to process: {len(all_requests)}")

    next_req = 0
    inflight: Dict[str, Dict[str, object]] = {}
    finished = 0
    total = len(all_requests)

    while next_req < total and len(inflight) < max_inflight:
        req = all_requests[next_req]
        engine.add_request(req["req_id"], req["prompt"], sampling_params)
        inflight[req["req_id"]] = req
        next_req += 1

    while inflight:
        request_outputs = engine.step()

        for out in request_outputs:
            if not out.finished:
                continue

            req = inflight[out.request_id]
            group_id = req["group_id"]
            bucket = req["bucket"]
            sample_idx = req["sample_idx"]
            gen_text = out.outputs[0].text if out.outputs else ""

            save_text(out_dir / f"generation_{group_id}_{bucket}_sample{sample_idx}.txt", gen_text)

            inflight.pop(out.request_id, None)
            finished += 1
            run_manifest["actual_generation_files"] += 1
            run_manifest["datasets"][bucket]["actual_generation_files"] += 1

            if next_req < total:
                req2 = all_requests[next_req]
                engine.add_request(req2["req_id"], req2["prompt"], sampling_params)
                inflight[req2["req_id"]] = req2
                next_req += 1

            if finished % 25 == 0 or finished == total:
                print(f"[{finished}/{total}] done")

    if args.verify_expected_count and run_manifest["actual_generation_files"] != run_manifest["expected_generation_files"]:
        raise RuntimeError(
            f"Generation count mismatch: expected {run_manifest['expected_generation_files']}, "
            f"got {run_manifest['actual_generation_files']}."
        )

    save_text(out_dir / "run_manifest.json", json.dumps(run_manifest, indent=2))
    print(f"Wrote run manifest: {out_dir / 'run_manifest.json'}")

    sweep_manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_idx": args.model_idx,
        "model_name": model_name,
        "seed": args.seed,
        "output_dir": str(out_dir),
        "expected_generation_files_total": run_manifest["expected_generation_files"],
        "actual_generation_files_total": run_manifest["actual_generation_files"],
    }
    sweep_manifest_path = args.output_root / "model_runs" / model_name / "sweep_manifest.json"
    save_text(sweep_manifest_path, json.dumps(sweep_manifest, indent=2))
    print(f"Wrote sweep manifest: {sweep_manifest_path}")
    print("\nAll random-S2ORC diversity generations complete.")


if __name__ == "__main__":
    main()
