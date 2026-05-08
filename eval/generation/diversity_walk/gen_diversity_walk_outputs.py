#!/usr/bin/env python3
"""
Diversity generation with citation random-walk perturbations.

For each selected validation example, each cited paper ID is replaced by the
endpoint of a bidirectional random walk over citation-network edges. The walk
length is controlled by --walk_steps to vary citation noise.
"""

from pathlib import Path
import argparse
import random
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import yaml

_DATA_LOADER_IMPORT_ERROR = None
try:
    from sft.data_loader import ResearchPlanDataset, SFTExample
except Exception as e:
    _DATA_LOADER_IMPORT_ERROR = e
    ResearchPlanDataset = object
    SFTExample = Any

NUM_SAMPLES_PER_INPUT = 5
NUM_INSTANCES_PER_DATASET = 25
RANDOM_SEED = 42
BASE_NETWORK_ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/network")
BASE_OUTPUT_ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_walk_outputs")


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


class CitationWalkResearchPlanDataset(ResearchPlanDataset):
    """ResearchPlanDataset variant with citation ID random walks."""

    def __init__(
        self,
        walk_steps: int,
        walk_retries: int = 32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.walk_steps = max(0, int(walk_steps))
        self.walk_retries = max(1, int(walk_retries))
        self._network_cache: Dict[str, Optional[Dict]] = {}
        self._paper_cache: Dict[str, Optional[str]] = {}

    def _load_network_cached(self, paper_id: str) -> Optional[Dict]:
        key = str(paper_id)
        if key not in self._network_cache:
            try:
                self._network_cache[key] = super()._load_network(int(key))
            except Exception:
                self._network_cache[key] = None
        return self._network_cache[key]

    def _load_paper_text(self, paper_id: str) -> Optional[str]:
        key = str(paper_id)
        if key not in self._paper_cache:
            self._paper_cache[key] = super()._load_paper_text(key)
        return self._paper_cache[key]

    @staticmethod
    def _neighbors_bidirectional(network: Dict, node_id: str) -> List[str]:
        neighbors: List[str] = []
        for edge in network.get("edges", []):
            src = str(edge.get("source", ""))
            tgt = str(edge.get("target", ""))
            if src == node_id and tgt:
                neighbors.append(tgt)
            elif tgt == node_id and src:
                neighbors.append(src)
        return list(dict.fromkeys(neighbors))

    def _walk_citation_id(self, start_id: str, rng: random.Random) -> str:
        if self.walk_steps == 0:
            return str(start_id)

        start = str(start_id)
        for _ in range(self.walk_retries):
            current = start
            success = True

            for _step in range(self.walk_steps):
                net = self._load_network_cached(current)
                if net is None:
                    success = False
                    break

                neighbors = self._neighbors_bidirectional(net, current)
                if not neighbors:
                    success = False
                    break

                current = rng.choice(neighbors)

            if success:
                return current

        return start

    def __getitem__(self, idx: int) -> SFTExample:
        paper_id, is_inferred = self.dataset_entries[idx]

        research_plan = self._load_markdown(paper_id, is_inferred)
        if research_plan is None:
            return self.return_empty_example()

        source_network = self._load_network_cached(str(paper_id))
        if source_network is None:
            return self.return_empty_example()

        target_ids = self._get_target_ids(source_network, str(paper_id))
        if len(target_ids) > self.max_citations:
            target_rng = random.Random(self.seed + idx)
            target_ids = target_rng.sample(target_ids, self.max_citations)

        walk_rng = random.Random(self.seed + idx + 1_000_003 * self.walk_steps)
        walked_target_ids = [self._walk_citation_id(tid, walk_rng) for tid in target_ids]

        source_paper = self._load_paper_text(str(paper_id)) or ""

        target_papers = []
        valid_target_ids = []
        for target_id in walked_target_ids:
            target_text = self._load_paper_text(target_id)
            if target_text is not None:
                target_papers.append(target_text)
                valid_target_ids.append(target_id)

        example = SFTExample(
            source_id=str(paper_id),
            source_paper=source_paper,
            target_ids=valid_target_ids,
            target_papers=target_papers,
            research_plan=research_plan,
            is_inferred=is_inferred,
            prompt_text="",
            full_text="",
        )

        prompt_text, full_text = self._format_prompt(example)
        example.prompt_text = prompt_text
        example.full_text = full_text
        return example


def get_paths(model_idx: int, walk_steps: int, create_out_dir: bool = True):
    if model_idx not in model_mapping:
        raise ValueError(f"Invalid model_idx {model_idx}. Must be one of {list(model_mapping.keys())}.")

    model_name, config_path = model_mapping[model_idx]

    model_path = Path("/lustre/fs0/scratch/shared/final_model_checkpoints") / model_name

    val_datasets_dir = Path("/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets")
    pkl_dataset_paths = {
        "target": val_datasets_dir / "val_target.pkl",
        "infer": val_datasets_dir / "val_infer.pkl",
    }

    out_dir = (
        BASE_OUTPUT_ROOT
        / f"walk_steps_{walk_steps}"
        / model_name
    )
    if create_out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    return model_path, config_path, pkl_dataset_paths, out_dir


def load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def get_source_id(ex, fallback: int) -> str:
    return str(getattr(ex, "source_id", getattr(ex, "s2orc_id", fallback)))


def apply_chat_template(tokenizer, prompt_text: str) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def select_instances(dataset, num_instances: int, seed: int) -> list:
    random.seed(seed)
    all_indices = list(range(len(dataset)))
    if len(all_indices) <= num_instances:
        return all_indices
    return random.sample(all_indices, num_instances)


def resolve_validation_pkls(target_pkl: Optional[str], infer_pkl: Optional[str]) -> Dict[str, Path]:
    if target_pkl and infer_pkl:
        return {"target": Path(target_pkl), "infer": Path(infer_pkl)}

    default_dir = Path("/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets")
    resolved_target = Path(target_pkl) if target_pkl else (default_dir / "val_target.pkl")
    resolved_infer = Path(infer_pkl) if infer_pkl else (default_dir / "val_infer.pkl")

    return {"target": resolved_target, "infer": resolved_infer}


def run_preflight(
    model_idx: int,
    model_path: Path,
    config_path: Path,
    pkl_dataset_paths: Dict[str, Path],
    network_root: Path,
) -> dict:
    errors = []
    warnings = []
    info = {
        "model_idx": model_idx,
        "model_path": str(model_path),
        "config_path": str(config_path),
        "network_root": str(network_root),
        "dataset_pkls": {k: str(v) for k, v in pkl_dataset_paths.items()},
    }

    if model_idx not in model_mapping:
        errors.append(f"Invalid model_idx: {model_idx}")
    if not model_path.exists():
        errors.append(f"Missing model checkpoint path: {model_path}")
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
    if cfg is not None:
        if "model" not in cfg or "model_name" not in cfg["model"]:
            warnings.append("Config missing required key: model.model_name (using checkpoint fallback tokenizer)")
        if "dataset" not in cfg or not isinstance(cfg["dataset"], dict):
            warnings.append("Config missing required key: dataset (dict) (using default dataset kwargs)")
    if "config_mode" not in info:
        info["config_mode"] = "checkpoint_fallback"

    for dtype, pkl_path in pkl_dataset_paths.items():
        if not pkl_path.exists():
            errors.append(f"Missing {dtype} validation pickle: {pkl_path}")
        elif pkl_path.stat().st_size == 0:
            errors.append(f"Empty {dtype} validation pickle: {pkl_path}")

    if not network_root.exists():
        errors.append(f"Missing network root: {network_root}")
    else:
        probe = None
        default_probe_dir = network_root / "0" / "0"
        if default_probe_dir.exists():
            probe = next(default_probe_dir.glob("*_citation_network.json"), None)
        if probe is None:
            first_level = sorted([d for d in network_root.iterdir() if d.is_dir()])[:5]
            for l1 in first_level:
                second_level = sorted([d for d in l1.iterdir() if d.is_dir()])[:5]
                for l2 in second_level:
                    probe = next(l2.glob("*_citation_network.json"), None)
                    if probe is not None:
                        break
                if probe is not None:
                    break
        if probe is None:
            errors.append(f"No citation network JSON files found under: {network_root}")
        else:
            info["network_probe_file"] = str(probe)
            try:
                parsed = json.loads(probe.read_text(encoding="utf-8"))
                if "edges" not in parsed or not isinstance(parsed["edges"], list):
                    errors.append(f"Probe network file missing list 'edges': {probe}")
            except Exception as e:
                errors.append(f"Failed to parse network probe file {probe}: {e}")

    if errors:
        raise RuntimeError("Preflight failed:\n- " + "\n- ".join(errors))

    info["warnings"] = warnings
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_idx", type=int, default=0)
    parser.add_argument("--walk_steps", type=int, default=None)
    parser.add_argument("--walk_start", type=int, default=0)
    parser.add_argument("--walk_end", type=int, default=20)
    parser.add_argument("--walk_retries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--network_root", type=str, default=str(BASE_NETWORK_ROOT))
    parser.add_argument("--val_target_pkl", type=str, default=None)
    parser.add_argument("--val_infer_pkl", type=str, default=None)
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--verify_expected_count", action="store_true")
    args = parser.parse_args()

    if args.walk_steps is not None:
        step_values = [int(args.walk_steps)]
    else:
        if args.walk_start < 0:
            raise ValueError("--walk_start must be >= 0")
        if args.walk_end < args.walk_start:
            raise ValueError("--walk_end must be >= --walk_start")
        step_values = list(range(args.walk_start, args.walk_end + 1))

    model_path, config_path, pkl_dataset_paths, _ = get_paths(
        args.model_idx, step_values[0], create_out_dir=not args.validate_only
    )
    pkl_dataset_paths = resolve_validation_pkls(args.val_target_pkl, args.val_infer_pkl)
    network_root = Path(args.network_root)

    preflight = run_preflight(
        model_idx=args.model_idx,
        model_path=model_path,
        config_path=Path(config_path),
        pkl_dataset_paths=pkl_dataset_paths,
        network_root=network_root,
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

    if _DATA_LOADER_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Generation mode requires sft.data_loader dependencies (e.g., torch). "
            f"Import error: {_DATA_LOADER_IMPORT_ERROR}"
        )

    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.llm_engine import LLMEngine
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception:
        from vllm import EngineArgs

    cfg = {}
    if Path(config_path).exists():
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

    sweep_manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_idx": args.model_idx,
        "model_name": model_mapping[args.model_idx][0],
        "walk_steps": step_values,
        "walk_retries": args.walk_retries,
        "seed": args.seed,
        "expected_generation_files_total": 0,
        "actual_generation_files_total": 0,
        "steps": {},
    }

    for walk_step in step_values:
        _, _, _, out_dir = get_paths(args.model_idx, walk_step, create_out_dir=not args.validate_only)
        run_manifest = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_idx": args.model_idx,
            "model_name": model_mapping[args.model_idx][0],
            "walk_steps": walk_step,
            "walk_retries": args.walk_retries,
            "seed": args.seed,
            "expected_generation_files": 0,
            "actual_generation_files": 0,
            "datasets": {},
        }

        for dataset_type, pkl_path in pkl_dataset_paths.items():
            print(f"\n{'='*60}")
            print(f"Processing {dataset_type} dataset: {pkl_path}")
            print(f"Walk steps: {walk_step}")
            print(f"{'='*60}")

            dataset_kwargs = dict(cfg.get("dataset", {}))
            dataset_kwargs["load_file"] = str(pkl_path)
            dataset_kwargs["seed"] = args.seed

            dataset = CitationWalkResearchPlanDataset(
                walk_steps=walk_step,
                walk_retries=args.walk_retries,
                **dataset_kwargs,
            )
            print(f"Dataset size: {len(dataset)}")

            selected_indices = select_instances(dataset, NUM_INSTANCES_PER_DATASET, args.seed)
            print(f"Selected {len(selected_indices)} instances for diversity evaluation")
            expected_count = len(selected_indices) * NUM_SAMPLES_PER_INPUT
            run_manifest["expected_generation_files"] += expected_count
            run_manifest["datasets"][dataset_type] = {
                "pkl_path": str(pkl_path),
                "selected_instances": len(selected_indices),
                "expected_generation_files": expected_count,
                "actual_generation_files": 0,
            }

            for idx in selected_indices:
                ex = dataset[idx]
                sid = get_source_id(ex, idx)
                save_text(out_dir / f"ground_truth_{sid}_{dataset_type}.txt", ex.research_plan)
                save_text(out_dir / f"input_{sid}_{dataset_type}.txt", ex.prompt_text)

            max_inflight = 64
            all_requests = []
            for idx in selected_indices:
                ex = dataset[idx]
                sid = get_source_id(ex, idx)
                formatted_prompt = apply_chat_template(tokenizer, ex.prompt_text)
                for sample_idx in range(NUM_SAMPLES_PER_INPUT):
                    req_id = f"w{walk_step}_{dataset_type}_{sid}_sample{sample_idx}"
                    all_requests.append(
                        {
                            "req_id": req_id,
                            "source_id": sid,
                            "dataset_type": dataset_type,
                            "sample_idx": sample_idx,
                            "prompt": formatted_prompt,
                        }
                    )

            print(f"Total requests to process: {len(all_requests)}")

            next_req = 0
            inflight = {}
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
                    sid = req["source_id"]
                    dtype = req["dataset_type"]
                    sample_idx = req["sample_idx"]
                    gen_text = out.outputs[0].text if out.outputs else ""

                    save_text(
                        out_dir / f"generation_{sid}_{dtype}_sample{sample_idx}.txt",
                        gen_text,
                    )

                    inflight.pop(out.request_id, None)
                    finished += 1

                    if next_req < total:
                        req2 = all_requests[next_req]
                        engine.add_request(req2["req_id"], req2["prompt"], sampling_params)
                        inflight[req2["req_id"]] = req2
                        next_req += 1

                    if finished % 25 == 0 or finished == total:
                        print(f"[walk={walk_step}] [{dataset_type}] [{finished}/{total}] done")

            run_manifest["datasets"][dataset_type]["actual_generation_files"] = finished
            run_manifest["actual_generation_files"] += finished

            print(f"Completed {dataset_type} dataset for walk={walk_step}.")

        if args.verify_expected_count and run_manifest["actual_generation_files"] != run_manifest["expected_generation_files"]:
            raise RuntimeError(
                f"Generation count mismatch for walk={walk_step}: expected {run_manifest['expected_generation_files']}, "
                f"got {run_manifest['actual_generation_files']}."
            )

        save_text(out_dir / "run_manifest.json", json.dumps(run_manifest, indent=2))
        print(f"Wrote run manifest: {out_dir / 'run_manifest.json'}")

        sweep_manifest["steps"][str(walk_step)] = {
            "out_dir": str(out_dir),
            "expected_generation_files": run_manifest["expected_generation_files"],
            "actual_generation_files": run_manifest["actual_generation_files"],
        }
        sweep_manifest["expected_generation_files_total"] += run_manifest["expected_generation_files"]
        sweep_manifest["actual_generation_files_total"] += run_manifest["actual_generation_files"]

    if args.verify_expected_count and (
        sweep_manifest["actual_generation_files_total"] != sweep_manifest["expected_generation_files_total"]
    ):
        raise RuntimeError(
            f"Sweep generation count mismatch: expected {sweep_manifest['expected_generation_files_total']}, "
            f"got {sweep_manifest['actual_generation_files_total']}."
        )

    sweep_manifest_path = BASE_OUTPUT_ROOT / "model_runs" / model_mapping[args.model_idx][0] / "sweep_manifest.json"
    save_text(sweep_manifest_path, json.dumps(sweep_manifest, indent=2))
    print(f"Wrote sweep manifest: {sweep_manifest_path}")
    print("\nAll citation-walk diversity generations complete.")


if __name__ == "__main__":
    main()
