#!/usr/bin/env python3
"""Generate repeated samples for the paper diversity evaluation.

Paper defaults are 5 samples for each of 100 held-out citation sets from both
the target and infer test splits.
"""
from pathlib import Path
import yaml
import argparse
import random
from typing import Optional

from transformers import AutoTokenizer
from sft.data_loader import ResearchPlanDataset

from vllm import SamplingParams
from vllm.engine.llm_engine import LLMEngine
try:
    from vllm.engine.arg_utils import EngineArgs
except Exception:
    from vllm import EngineArgs

try:
    from eval.common.paper_registry import (
        DIVERSITY_OUTPUT_ROOT,
        PAPER_NUM_CITATION_SETS,
        PAPER_NUM_SAMPLES,
        PAPER_RANDOM_SEED,
        PAPER_SPLIT,
        dataset_pickle,
    )
except Exception:
    from common.paper_registry import (
        DIVERSITY_OUTPUT_ROOT,
        PAPER_NUM_CITATION_SETS,
        PAPER_NUM_SAMPLES,
        PAPER_RANDOM_SEED,
        PAPER_SPLIT,
        dataset_pickle,
    )

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

NUM_SAMPLES_PER_INPUT = PAPER_NUM_SAMPLES
NUM_INSTANCES_PER_DATASET = PAPER_NUM_CITATION_SETS
RANDOM_SEED = PAPER_RANDOM_SEED  # For reproducible instance selection

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

model_mapping = {
    # Models without any training
    0: ("Q4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    1: ("Q303-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    2: ("G4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/config.yaml"),
    3: ("G27-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/config.yaml"),

    # Models trained on both
    4: ("Q4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    5: ("Q303-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    6: ("G4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=True/config.yaml"),
    7: ("G27-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/config.yaml"),
    8: ("Q4-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=True/config.yaml"),
    9: ("Q32-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=True/config.yaml"),

    # Models trained on inference only
    10: ("Q4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=False/config.yaml"),
    11: ("Q303-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=False/config.yaml"),
    12: ("G4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=False/config.yaml"),
    13: ("G27-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=False/config.yaml"),
    14: ("Q4-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=False/config.yaml"),
    15: ("Q32-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=False/config.yaml"),

    # Models trained on target only
    16: ("Q4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=False_scan_target=True/config.yaml"),
    17: ("Q303-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=False_scan_target=True/config.yaml"),
    18: ("G4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/config.yaml"),
    19: ("G27-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=False_scan_target=True/config.yaml"),
    20: ("Q4-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=False_scan_target=True/config.yaml"),
    21: ("Q32-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=False_scan_target=True/config.yaml"),

    # Llama paper variants
    22: ("L3.2-3B-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=meta-llama_Llama-3.2-3B-Instruct_scan_inferred=True_scan_target=True/config.yaml"),
    23: ("L3.2-3B-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=meta-llama_Llama-3.2-3B-Instruct_scan_inferred=True_scan_target=True/config.yaml"),
    24: ("L3.2-3B-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=meta-llama_Llama-3.2-3B-Instruct_scan_inferred=True_scan_target=False/config.yaml"),
    25: ("L3.2-3B-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=meta-llama_Llama-3.2-3B-Instruct_scan_inferred=False_scan_target=True/config.yaml"),
    26: ("L3.1-70B-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=meta-llama_Llama-3.1-70B-Instruct_scan_inferred=True_scan_target=True/config.yaml"),
    27: ("L3.1-70B-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=meta-llama_Llama-3.1-70B-Instruct_scan_inferred=True_scan_target=True/config.yaml"),
    28: ("L3.1-70B-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=meta-llama_Llama-3.1-70B-Instruct_scan_inferred=True_scan_target=False/config.yaml"),
    29: ("L3.1-70B-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=meta-llama_Llama-3.1-70B-Instruct_scan_inferred=False_scan_target=True/config.yaml"),
}


def get_paths(
    model_idx: int,
    split: str = PAPER_SPLIT,
    output_root: Path = DIVERSITY_OUTPUT_ROOT,
    target_pkl: Optional[Path] = None,
    infer_pkl: Optional[Path] = None,
):
    if model_idx not in model_mapping:
        raise ValueError(f"Invalid model_idx {model_idx}. Must be one of {list(model_mapping.keys())}.")

    model_name, config_path = model_mapping[model_idx]

    model_path = Path(
        "/lustre/fs0/scratch/shared/final_model_checkpoints/" + model_name
    )

    pkl_dataset_paths = {
        "target": target_pkl or dataset_pickle(split, "target"),
        "infer": infer_pkl or dataset_pickle(split, "infer"),
    }

    out_dir = output_root / model_name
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
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return formatted


def select_instances(dataset, num_instances: int, seed: int) -> list:
    """Select a random subset of instance indices."""
    random.seed(seed)
    all_indices = list(range(len(dataset)))
    if len(all_indices) <= num_instances:
        return all_indices
    return random.sample(all_indices, num_instances)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_idx", type=int, default=0,
                        help="Index of the model to use from model_mapping.")
    parser.add_argument("--split", default=PAPER_SPLIT, choices=["train", "val", "test"],
                        help="Dataset split prefix used for <split>_target.pkl and <split>_infer.pkl.")
    parser.add_argument("--num_instances_per_dataset", type=int, default=NUM_INSTANCES_PER_DATASET,
                        help="Number of citation sets to sample from each dataset kind.")
    parser.add_argument("--num_samples_per_input", type=int, default=NUM_SAMPLES_PER_INPUT,
                        help="Number of stochastic generations per citation set.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for selecting citation sets.")
    parser.add_argument("--output_root", type=Path, default=DIVERSITY_OUTPUT_ROOT,
                        help="Root directory where per-model diversity outputs are written.")
    parser.add_argument("--target_pkl", type=Path, default=None,
                        help="Optional explicit target pickle path.")
    parser.add_argument("--infer_pkl", type=Path, default=None,
                        help="Optional explicit infer pickle path.")
    args = parser.parse_args()

    model_path, config_path, pkl_dataset_paths, out_dir = get_paths(
        args.model_idx,
        split=args.split,
        output_root=args.output_root,
        target_pkl=args.target_pkl,
        infer_pkl=args.infer_pkl,
    )

    cfg = load_yaml(config_path)
    tokenizer_name = cfg["model"]["model_name"]

    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=True,
    )

    # Sampling params - using temperature for diversity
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

    for dataset_type, pkl_path in pkl_dataset_paths.items():
        if not pkl_path.exists():
            raise FileNotFoundError(
                f"Missing {dataset_type} dataset pickle: {pkl_path}. "
                "Pass --split or --target_pkl/--infer_pkl if the paper split lives elsewhere."
            )
        print(f"\n{'='*60}")
        print(f"Processing {dataset_type} dataset: {pkl_path}")
        print(f"{'='*60}")

        dataset_kwargs = dict(cfg["dataset"])
        dataset_kwargs["load_file"] = str(pkl_path)

        print("Loading dataset via ResearchPlanDataset...")
        dataset = ResearchPlanDataset(**dataset_kwargs)
        print(f"Dataset size: {len(dataset)}")

        # Select subset of instances
        selected_indices = select_instances(dataset, args.num_instances_per_dataset, args.seed)
        print(f"Selected {len(selected_indices)} instances for diversity evaluation")

        # Save ground truths and inputs for selected instances
        print(f"Writing ground truth and input files for {dataset_type}...")
        for idx in selected_indices:
            ex = dataset[idx]
            sid = get_source_id(ex, idx)
            save_text(out_dir / f"ground_truth_{sid}_{dataset_type}.txt", ex.research_plan)
            save_text(out_dir / f"input_{sid}_{dataset_type}.txt", ex.prompt_text)

        # Build all requests: 5 samples per instance
        max_inflight = 64
        all_requests = []
        for idx in selected_indices:
            ex = dataset[idx]
            sid = get_source_id(ex, idx)
            formatted_prompt = apply_chat_template(tokenizer, ex.prompt_text)
            for sample_idx in range(args.num_samples_per_input):
                req_id = f"{dataset_type}_{sid}_sample{sample_idx}"
                all_requests.append({
                    "req_id": req_id,
                    "prompt": formatted_prompt,
                    "source_id": sid,
                    "dataset_type": dataset_type,
                    "sample_idx": sample_idx,
                })

        print(f"Total requests to process: {len(all_requests)}")

        next_req = 0
        inflight = {}
        finished = 0
        total = len(all_requests)

        # Prime the engine
        while next_req < total and len(inflight) < max_inflight:
            req = all_requests[next_req]
            engine.add_request(req["req_id"], req["prompt"], sampling_params)
            inflight[req["req_id"]] = req
            next_req += 1

        # Process requests
        while inflight:
            request_outputs = engine.step()

            for out in request_outputs:
                if not out.finished:
                    continue

                req_id = out.request_id
                req = inflight[req_id]
                sid = req["source_id"]
                dtype = req["dataset_type"]
                sample_idx = req["sample_idx"]

                gen_text = out.outputs[0].text if out.outputs else ""

                # Save with sample index in filename
                save_text(
                    out_dir / f"generation_{sid}_{dtype}_sample{sample_idx}.txt",
                    gen_text
                )

                inflight.pop(req_id, None)
                finished += 1

                # Refill inflight
                if next_req < total:
                    req = all_requests[next_req]
                    engine.add_request(req["req_id"], req["prompt"], sampling_params)
                    inflight[req["req_id"]] = req
                    next_req += 1

                if finished % 25 == 0 or finished == total:
                    print(f"[{dataset_type}] [{finished}/{total}] done")

        print(f"Completed {dataset_type} dataset.")

    print("\nAll diversity generations complete.")


if __name__ == "__main__":
    main()
