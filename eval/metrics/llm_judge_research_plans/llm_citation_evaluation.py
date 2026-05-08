#!/usr/bin/env python3
"""
LLM-as-Judge Citation Quality Evaluation

Evaluates how appropriate each citation is within generated research plans
using a large language model (Qwen3-235B) as the judge.

Each citation in the generation is scored on a 1-5 Likert scale:
  1 = Poor: Citation is irrelevant or misplaced
  2 = Below Average: Citation is marginally relevant but poorly integrated
  3 = Average: Citation is relevant but integration could be improved
  4 = Good: Citation is relevant and well-integrated
  5 = Excellent: Citation is highly relevant and expertly integrated

The evaluation uses 4-shot prompting with annotated examples.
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
OUT_CSV = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/statistics/llm_citation_evaluation.csv")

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

# Citation pattern
CITATION_PATTERN = re.compile(r"\[\[(\d+)\]\]")


# ============================================================
# Annotation Placeholders
# ============================================================
#
# INSTRUCTIONS FOR ANNOTATION:
# 1. Select 4 papers from the dataset to use as few-shot examples
# 2. For each paper, provide:
#    - paper_id: The corpus ID from the filename
#    - dataset_type: "target" or "infer"
#    - model_name: Which model directory the example comes from
#    - citation_scores: Dict mapping each citation number to a score (1-5)
#
# The input and generation text will be loaded from files automatically.
# These 4 examples will be used for BOTH citation and replication evaluation.

ANNOTATED_EXAMPLES = [
    {
        "paper_id": "PLACEHOLDER_ID_1",
        "dataset_type": "target",  # or "infer"
        "model_name": "Q4-I-Both",  # source model for this example
        "citation_scores": {
            # Map citation number -> score (1-5)
            # e.g., "1": 4, "2": 5, "3": 3, ...
            # FILL IN AFTER ANNOTATION
        }
    },
    {
        "paper_id": "PLACEHOLDER_ID_2",
        "dataset_type": "target",
        "model_name": "Q4-I-Both",
        "citation_scores": {
            # FILL IN AFTER ANNOTATION
        }
    },
    {
        "paper_id": "PLACEHOLDER_ID_3",
        "dataset_type": "infer",
        "model_name": "Q303-I-Both",
        "citation_scores": {
            # FILL IN AFTER ANNOTATION
        }
    },
    {
        "paper_id": "PLACEHOLDER_ID_4",
        "dataset_type": "infer",
        "model_name": "Q303-I-Both",
        "citation_scores": {
            # FILL IN AFTER ANNOTATION
        }
    },
]

# Set of (paper_id, dataset_type) tuples that were used for annotation
# These will be tracked separately in results
ANNOTATED_PAPER_IDS = set()
for ex in ANNOTATED_EXAMPLES:
    ANNOTATED_PAPER_IDS.add((ex["paper_id"], ex["dataset_type"]))


# ============================================================
# Data Structures
# ============================================================

@dataclass
class CitationEvalResult:
    """Results for citation evaluation of a single generation."""
    paper_id: str
    dataset_type: str
    num_citations: int
    citation_scores: Dict[str, int]  # citation_num -> score
    mean_score: float
    is_annotated: bool  # Whether this was one of the few-shot examples


# ============================================================
# Prompt Construction (Qwen3 Chat Template)
# ============================================================

SYSTEM_PROMPT = """You are an expert research methodology evaluator. Your task is to assess the quality and appropriateness of citations within generated research plans.

For each citation marked as [[N]] in the text, evaluate how well it is integrated and whether it appears to be relevant based on the surrounding context.

Score each citation on a 1-5 scale:
1 = Poor: Citation appears irrelevant or completely misplaced
2 = Below Average: Citation is marginally relevant but poorly integrated
3 = Average: Citation seems relevant but integration could be improved
4 = Good: Citation is relevant and well-integrated into the text
5 = Excellent: Citation is highly relevant and expertly integrated

Respond with ONLY a JSON object mapping citation numbers to scores.
Example response format: {"1": 4, "2": 5, "3": 3, "4": 4}"""


def format_few_shot_example(example: dict, base_dir: Path) -> Tuple[str, str]:
    """Format a single annotated example as (user_message, assistant_response)."""
    paper_id = example["paper_id"]
    dtype = example["dataset_type"]
    model_name = example["model_name"]
    scores = example["citation_scores"]

    # Load input and generation text
    model_dir = base_dir / model_name
    input_path = model_dir / f"input_{paper_id}_{dtype}.txt"
    gen_path = model_dir / f"generation_{paper_id}_{dtype}.txt"

    input_text = input_path.read_text(encoding="utf-8") if input_path.exists() else "[INPUT NOT FOUND]"
    gen_text = gen_path.read_text(encoding="utf-8") if gen_path.exists() else "[GENERATION NOT FOUND]"

    user_message = f"""Evaluate the citation quality in this generation.

INPUT:
{input_text}

GENERATION:
{gen_text}

Provide citation scores as JSON."""

    assistant_response = json.dumps(scores)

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
    """Format the full prompt for citation evaluation using chat template."""
    final_user_message = f"""Evaluate the citation quality in this generation.

INPUT:
{input_text}

GENERATION:
{generation_text}

Provide citation scores as JSON."""

    return format_chat_prompt(SYSTEM_PROMPT, few_shot_messages, final_user_message)


# ============================================================
# Evaluation Logic
# ============================================================

def extract_citations(text: str) -> List[str]:
    """Extract all citation numbers from text."""
    return CITATION_PATTERN.findall(text)


def parse_citation_scores(response: str) -> Optional[Dict[str, int]]:
    """Parse the LLM response into citation scores."""
    try:
        # Try to extract JSON from the response
        # Handle cases where the model might include extra text
        json_match = re.search(r'\{[^{}]+\}', response)
        if json_match:
            scores = json.loads(json_match.group())
            # Validate scores are in range 1-5
            validated = {}
            for k, v in scores.items():
                if isinstance(v, (int, float)) and 1 <= v <= 5:
                    validated[str(k)] = int(v)
            return validated if validated else None
    except (json.JSONDecodeError, ValueError):
        pass
    return None


class CitationEvaluator:
    """Evaluates citation quality using LLM-as-judge."""

    def __init__(self, engine: LLMEngine, base_dir: Path):
        self.engine = engine
        self.base_dir = base_dir
        self.few_shot_messages = self._prepare_few_shot_messages()
        self.sampling_params = SamplingParams(
            temperature=0.1,  # Low temperature for consistent scoring
            top_p=0.9,
            max_tokens=512,  # Citation scores JSON should be short
        )
        self.request_counter = 0

    def _prepare_few_shot_messages(self) -> List[Tuple[str, str]]:
        """Prepare the few-shot examples from annotations as (user, assistant) pairs."""
        messages = []
        for ex in ANNOTATED_EXAMPLES:
            if ex["paper_id"].startswith("PLACEHOLDER"):
                continue  # Skip unfilled placeholders
            messages.append(format_few_shot_example(ex, self.base_dir))
        return messages

    def evaluate_single(
        self,
        paper_id: str,
        dataset_type: str,
        model_dir: Path
    ) -> Optional[CitationEvalResult]:
        """Evaluate citations for a single generation."""
        input_path = model_dir / f"input_{paper_id}_{dataset_type}.txt"
        gen_path = model_dir / f"generation_{paper_id}_{dataset_type}.txt"

        if not input_path.exists() or not gen_path.exists():
            return None

        input_text = input_path.read_text(encoding="utf-8")
        gen_text = gen_path.read_text(encoding="utf-8")

        # Extract citations from generation
        citations = extract_citations(gen_text)
        if not citations:
            return None  # No citations to evaluate

        # Format prompt with chat template
        prompt = format_evaluation_prompt(input_text, gen_text, self.few_shot_messages)

        # Submit to engine and get response
        self.request_counter += 1
        req_id = f"citation_eval_{self.request_counter}"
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
        scores = parse_citation_scores(response_text)
        if scores is None:
            return None

        # Calculate mean score
        score_values = list(scores.values())
        mean_score = sum(score_values) / len(score_values) if score_values else 0.0

        is_annotated = (paper_id, dataset_type) in ANNOTATED_PAPER_IDS

        return CitationEvalResult(
            paper_id=paper_id,
            dataset_type=dataset_type,
            num_citations=len(citations),
            citation_scores=scores,
            mean_score=mean_score,
            is_annotated=is_annotated
        )

    def evaluate_directory(
        self,
        model_name: str,
        dataset_type: str
    ) -> List[CitationEvalResult]:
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


def aggregate_results(results: List[CitationEvalResult]) -> Dict[str, float]:
    """Aggregate citation evaluation results."""
    if not results:
        return {}

    scores = [r.mean_score for r in results]
    num_citations = [r.num_citations for r in results]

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
        "mean_citations_per_paper": float(np.mean(num_citations)),
    }

    if non_annotated:
        non_ann_scores = [r.mean_score for r in non_annotated]
        agg["mean_score_non_annotated"] = float(np.mean(non_ann_scores))
        agg["std_score_non_annotated"] = float(np.std(non_ann_scores))

    return agg


# ============================================================
# Main
# ============================================================

def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Check if annotations are filled in
    unfilled = [ex for ex in ANNOTATED_EXAMPLES if ex["paper_id"].startswith("PLACEHOLDER")]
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

    evaluator = CitationEvaluator(engine, BASE_DIR)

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
                f"Mean Citation Score ({dtype})": f"{agg.get('mean_score', 0):.3f}",
                f"Std Citation Score ({dtype})": f"{agg.get('std_score', 0):.3f}",
                f"Min Citation Score ({dtype})": f"{agg.get('min_score', 0):.3f}",
                f"Max Citation Score ({dtype})": f"{agg.get('max_score', 0):.3f}",
                f"Median Citation Score ({dtype})": f"{agg.get('median_score', 0):.3f}",
                f"Mean Citations/Paper ({dtype})": f"{agg.get('mean_citations_per_paper', 0):.1f}",
            })

            if "mean_score_non_annotated" in agg:
                row[f"Mean Score Non-Annotated ({dtype})"] = f"{agg['mean_score_non_annotated']:.3f}"

            print(f"    Mean citation score: {agg.get('mean_score', 0):.3f}")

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

    print(f"\nSaved citation evaluation results to:\n  {OUT_CSV}")


if __name__ == "__main__":
    main()
