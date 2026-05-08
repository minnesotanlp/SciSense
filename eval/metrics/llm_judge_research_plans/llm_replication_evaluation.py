#!/usr/bin/env python3
"""
LLM-as-Judge Structure Replication Evaluation

Evaluates how well generated research plans replicate the structural patterns
and methodological organization of the input paper using a large language model
(Qwen3-235B) as the judge.

Each generation is scored on a 1-5 Likert scale:
  1 = Poor: Structure bears no resemblance to input paper's organization
  2 = Below Average: Some structural elements present but poorly organized
  3 = Average: Basic structure is replicated but lacks key organizational elements
  4 = Good: Structure closely follows input paper with minor deviations
  5 = Excellent: Structure expertly replicates input paper's methodology and organization

The evaluation uses 4-shot prompting with annotated examples (same examples
as citation evaluation, but with replication scores).
Uses Qwen3 chat template format for proper instruction following.
"""

import re
import csv
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

import numpy as np

# vLLM engine-level APIs
from vllm import SamplingParams
from vllm.engine.llm_engine import LLMEngine
try:
    from vllm.engine.arg_utils import EngineArgs
except Exception:
    from vllm import EngineArgs

# ============================================================
# Configuration
# ============================================================

# Model path for the judge LLM
JUDGE_MODEL_PATH = "/lustre/fs0/scratch/jmooney/hf_cache/hub/models--Qwen--Qwen3-235B-A22B-Instruct-2507/snapshots/ac9c66cc9b46af7306746a9250f23d47083d689e"

# Data directories
BASE_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/final_example_outputs")
OUT_CSV = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/statistics/llm_replication_evaluation.csv")

# Dataset types
DATASET_TYPES = ["target", "infer"]

# Q-I style models to evaluate
MODELS_TO_EVALUATE = [
    "Q4-I-None",
    "Q4-I-Both",
    "Q4-I-Infer",
    "Q4-I-Target",
    "Q303-I-None",
    "Q303-I-Both",
    "Q303-I-Infer",
    "Q303-I-Target",
]


# ============================================================
# Annotation Placeholders
# ============================================================
#
# INSTRUCTIONS FOR ANNOTATION:
# 1. Use the SAME 4 papers as citation evaluation
# 2. For each paper, provide:
#    - paper_id: The corpus ID from the filename
#    - dataset_type: "target" or "infer"
#    - model_name: Which model directory the example comes from
#    - replication_score: Single score (1-5) for structural replication
#
# The input and generation text will be loaded from files automatically.

ANNOTATED_EXAMPLES = [
    {
        "paper_id": "PLACEHOLDER_ID_1",
        "dataset_type": "target",  # or "infer"
        "model_name": "Q4-I-Both",  # source model for this example
        "replication_score": 0,  # FILL IN: 1-5 score
    },
    {
        "paper_id": "PLACEHOLDER_ID_2",
        "dataset_type": "target",
        "model_name": "Q4-I-Both",
        "replication_score": 0,  # FILL IN: 1-5 score
    },
    {
        "paper_id": "PLACEHOLDER_ID_3",
        "dataset_type": "infer",
        "model_name": "Q303-I-Both",
        "replication_score": 0,  # FILL IN: 1-5 score
    },
    {
        "paper_id": "PLACEHOLDER_ID_4",
        "dataset_type": "infer",
        "model_name": "Q303-I-Both",
        "replication_score": 0,  # FILL IN: 1-5 score
    },
]

# Set of (paper_id, dataset_type) tuples that were used for annotation
ANNOTATED_PAPER_IDS = set()
for ex in ANNOTATED_EXAMPLES:
    ANNOTATED_PAPER_IDS.add((ex["paper_id"], ex["dataset_type"]))


# ============================================================
# Data Structures
# ============================================================

@dataclass
class ReplicationEvalResult:
    """Results for replication evaluation of a single generation."""
    paper_id: str
    dataset_type: str
    replication_score: int
    is_annotated: bool


# ============================================================
# Prompt Construction (Qwen3 Chat Template)
# ============================================================

SYSTEM_PROMPT = """You are an expert research methodology evaluator. Your task is to assess how well a generated research plan replicates the structural organization and methodological approach of the input paper.

Consider the following aspects:
- Does the generation follow a similar organizational structure (sections, flow)?
- Does it replicate the methodological approach and experimental design patterns?
- Does it maintain similar levels of detail in comparable sections?
- Does it follow the same logical progression of ideas?

Score the structural replication on a 1-5 scale:
1 = Poor: Structure bears no resemblance to input paper's organization
2 = Below Average: Some structural elements present but poorly organized
3 = Average: Basic structure is replicated but lacks key organizational elements
4 = Good: Structure closely follows input paper with minor deviations
5 = Excellent: Structure expertly replicates input paper's methodology and organization

Respond with ONLY a single integer from 1 to 5."""


def format_few_shot_example(example: dict, base_dir: Path) -> Tuple[str, str]:
    """Format a single annotated example as (user_message, assistant_response)."""
    paper_id = example["paper_id"]
    dtype = example["dataset_type"]
    model_name = example["model_name"]
    score = example["replication_score"]

    # Load input and generation text
    model_dir = base_dir / model_name
    input_path = model_dir / f"input_{paper_id}_{dtype}.txt"
    gen_path = model_dir / f"generation_{paper_id}_{dtype}.txt"

    input_text = input_path.read_text(encoding="utf-8") if input_path.exists() else "[INPUT NOT FOUND]"
    gen_text = gen_path.read_text(encoding="utf-8") if gen_path.exists() else "[GENERATION NOT FOUND]"

    user_message = f"""Evaluate how well this generation replicates the structure of the input.

INPUT:
{input_text}

GENERATION:
{gen_text}

Provide a single replication score (1-5)."""

    assistant_response = str(score)

    return user_message, assistant_response


def format_chat_prompt(system: str, messages: List[Tuple[str, str]], final_user_message: str) -> str:
    """
    Format prompt using Qwen3 chat template.

    Args:
        system: System prompt
        messages: List of (user, assistant) message pairs for few-shot examples
        final_user_message: The final user message to evaluate

    Returns:
        Formatted prompt string with Qwen3 chat template
    """
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n"

    for user_msg, assistant_msg in messages:
        prompt += f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n{assistant_msg}<|im_end|>\n"

    prompt += f"<|im_start|>user\n{final_user_message}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"

    return prompt


def format_evaluation_prompt(input_text: str, generation_text: str, few_shot_messages: List[Tuple[str, str]]) -> str:
    """Format the full prompt for replication evaluation using chat template."""
    final_user_message = f"""Evaluate how well this generation replicates the structure of the input.

INPUT:
{input_text}

GENERATION:
{generation_text}

Provide a single replication score (1-5)."""

    return format_chat_prompt(SYSTEM_PROMPT, few_shot_messages, final_user_message)


# ============================================================
# Evaluation Logic
# ============================================================

def parse_replication_score(response: str) -> Optional[int]:
    """Parse the LLM response into a replication score."""
    # Look for a single digit 1-5
    match = re.search(r'\b([1-5])\b', response.strip())
    if match:
        return int(match.group(1))
    return None


class ReplicationEvaluator:
    """Evaluates structural replication using LLM-as-judge."""

    def __init__(self, engine: LLMEngine, base_dir: Path):
        self.engine = engine
        self.base_dir = base_dir
        self.few_shot_messages = self._prepare_few_shot_messages()
        self.sampling_params = SamplingParams(
            temperature=0.1,  # Low temperature for consistent scoring
            top_p=0.9,
            max_tokens=16,  # Just need a single digit
        )
        self.request_counter = 0

    def _prepare_few_shot_messages(self) -> List[Tuple[str, str]]:
        """Prepare the few-shot examples from annotations as (user, assistant) pairs."""
        messages = []
        for ex in ANNOTATED_EXAMPLES:
            if ex["paper_id"].startswith("PLACEHOLDER"):
                continue  # Skip unfilled placeholders
            if ex["replication_score"] == 0:
                continue  # Skip unfilled scores
            messages.append(format_few_shot_example(ex, self.base_dir))
        return messages

    def evaluate_single(
        self,
        paper_id: str,
        dataset_type: str,
        model_dir: Path
    ) -> Optional[ReplicationEvalResult]:
        """Evaluate replication for a single generation."""
        input_path = model_dir / f"input_{paper_id}_{dataset_type}.txt"
        gen_path = model_dir / f"generation_{paper_id}_{dataset_type}.txt"

        if not input_path.exists() or not gen_path.exists():
            return None

        input_text = input_path.read_text(encoding="utf-8")
        gen_text = gen_path.read_text(encoding="utf-8")

        # Format prompt with chat template
        prompt = format_evaluation_prompt(input_text, gen_text, self.few_shot_messages)

        # Submit to engine and get response
        self.request_counter += 1
        req_id = f"replication_eval_{self.request_counter}"
        self.engine.add_request(req_id, prompt, self.sampling_params)

        # Step until complete
        response_text = ""
        while True:
            outputs = self.engine.step()
            for out in outputs:
                if out.request_id == req_id and out.finished:
                    response_text = out.outputs[0].text if out.outputs else ""
                    break
            if response_text:
                break

        # Parse response
        score = parse_replication_score(response_text)
        if score is None:
            return None

        is_annotated = (paper_id, dataset_type) in ANNOTATED_PAPER_IDS

        return ReplicationEvalResult(
            paper_id=paper_id,
            dataset_type=dataset_type,
            replication_score=score,
            is_annotated=is_annotated
        )

    def evaluate_directory(
        self,
        model_name: str,
        dataset_type: str
    ) -> List[ReplicationEvalResult]:
        """Evaluate all generations for a model and dataset type."""
        model_dir = self.base_dir / model_name
        if not model_dir.exists():
            return []

        # Find all generation files for this dataset type
        gen_files = sorted(model_dir.glob(f"generation_*_{dataset_type}.txt"))

        results = []
        for gen_path in gen_files:
            match = re.match(rf"generation_(\d+)_{dataset_type}\.txt", gen_path.name)
            if not match:
                continue

            paper_id = match.group(1)
            result = self.evaluate_single(paper_id, dataset_type, model_dir)
            if result:
                results.append(result)
                if len(results) % 10 == 0:
                    print(f"    Evaluated {len(results)} papers...")

        return results


def aggregate_results(results: List[ReplicationEvalResult]) -> Dict[str, float]:
    """Aggregate replication evaluation results."""
    if not results:
        return {}

    scores = [r.replication_score for r in results]

    # Separate annotated vs non-annotated
    annotated = [r for r in results if r.is_annotated]
    non_annotated = [r for r in results if not r.is_annotated]

    agg = {
        "n_total": len(results),
        "n_annotated": len(annotated),
        "n_non_annotated": len(non_annotated),
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "min_score": float(np.min(scores)),
        "max_score": float(np.max(scores)),
        "median_score": float(np.median(scores)),
    }

    # Score distribution
    for i in range(1, 6):
        agg[f"count_score_{i}"] = sum(1 for s in scores if s == i)

    if non_annotated:
        non_ann_scores = [r.replication_score for r in non_annotated]
        agg["mean_score_non_annotated"] = float(np.mean(non_ann_scores))
        agg["std_score_non_annotated"] = float(np.std(non_ann_scores))

    return agg


# ============================================================
# Main
# ============================================================

def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Check if annotations are filled in
    unfilled = [ex for ex in ANNOTATED_EXAMPLES if ex["paper_id"].startswith("PLACEHOLDER") or ex["replication_score"] == 0]
    if unfilled:
        print(f"WARNING: {len(unfilled)} annotation placeholders not filled in.")
        print("Please fill in ANNOTATED_EXAMPLES before running evaluation.")
        print("Continuing with available examples for testing...")

    # Initialize vLLM engine
    print("Initializing vLLM engine with judge model...")
    engine_args = EngineArgs(
        model=JUDGE_MODEL_PATH,
        trust_remote_code=True,
        tensor_parallel_size=8,
        gpu_memory_utilization=0.90,
        max_model_len=65536,  # Large context for few-shot + evaluation
    )
    engine = LLMEngine.from_engine_args(engine_args)

    evaluator = ReplicationEvaluator(engine, BASE_DIR)

    rows = []

    for model_name in MODELS_TO_EVALUATE:
        print(f"\n{'='*60}")
        print(f"Evaluating model: {model_name}")
        print(f"{'='*60}")

        row = {"Model": model_name}

        for dtype in DATASET_TYPES:
            print(f"\n  Processing {dtype} dataset...")
            results = evaluator.evaluate_directory(model_name, dtype)

            if not results:
                print(f"    No valid results for {dtype}")
                continue

            print(f"    Evaluated {len(results)} papers")

            agg = aggregate_results(results)

            # Add to row with dataset type suffix
            row.update({
                f"N Total ({dtype})": agg.get("n_total", 0),
                f"N Non-Annotated ({dtype})": agg.get("n_non_annotated", 0),
                f"Mean Replication Score ({dtype})": f"{agg.get('mean_score', 0):.3f}",
                f"Std Replication Score ({dtype})": f"{agg.get('std_score', 0):.3f}",
                f"Min Replication Score ({dtype})": f"{agg.get('min_score', 0):.0f}",
                f"Max Replication Score ({dtype})": f"{agg.get('max_score', 0):.0f}",
                f"Median Replication Score ({dtype})": f"{agg.get('median_score', 0):.1f}",
            })

            # Score distribution
            for i in range(1, 6):
                row[f"Count Score {i} ({dtype})"] = agg.get(f"count_score_{i}", 0)

            if "mean_score_non_annotated" in agg:
                row[f"Mean Score Non-Annotated ({dtype})"] = f"{agg['mean_score_non_annotated']:.3f}"

            print(f"    Mean replication score: {agg.get('mean_score', 0):.3f}")

        rows.append(row)

    if not rows:
        raise RuntimeError("No results to write.")

    # Write CSV
    all_fieldnames = set()
    for r in rows:
        all_fieldnames.update(r.keys())
    fieldnames = ["Model"] + sorted(f for f in all_fieldnames if f != "Model")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\nSaved replication evaluation results to:\n  {OUT_CSV}")


if __name__ == "__main__":
    main()
