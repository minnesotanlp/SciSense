"""Paper-facing evaluation registry.

This module keeps the evaluation matrix in one place. It intentionally covers
only the experiments needed for paper evaluation, not RL-quality or SFT-ablation
analyses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


DATA_ROOT = Path(os.environ.get("SCISENSE_DATA_ROOT", "/lustre/fs0/scratch/jmooney/sciphi-data"))
EVAL_ROOT = Path(os.environ.get("SCISENSE_EVAL_ROOT", str(DATA_ROOT / "eval")))
DIVERSITY_OUTPUT_ROOT = Path(
    os.environ.get("SCISENSE_DIVERSITY_OUTPUT_ROOT", str(EVAL_ROOT / "diversity_outputs"))
)
DATASET_ROOT = Path(
    os.environ.get("SCISENSE_DATASET_ROOT", str(DATA_ROOT / "sft_results" / "datasets"))
)
HF_CHECKPOINT_ROOT = Path(
    os.environ.get("SCISENSE_HF_CHECKPOINT_ROOT", "/lustre/fs0/scratch/shared/final_model_checkpoints")
)

PAPER_SPLIT = "test"
PAPER_NUM_CITATION_SETS = 100
PAPER_NUM_SAMPLES = 5
PAPER_RANDOM_SEED = 42

DEFAULT_EMBEDDING_MODEL = os.environ.get("SCISENSE_EMBEDDING_MODEL", "jinaai/jina-embeddings-v3")
DEFAULT_JUDGE_MODEL_PATH = Path(
    os.environ.get(
        "SCISENSE_JUDGE_MODEL_PATH",
        "/lustre/fs0/scratch/jmooney/hf_cache/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/latest",
    )
)

CODEGEN_AGENT = "gpt-5.3-codex"
CODEGEN_REASONING_EFFORT = "high"
CODEGEN_NUM_SETS = 5
CODEGEN_ARTIFACT_OVERALL_WEIGHTS = {
    "executability": 0.35,
    "scientific_grounding": 0.30,
    "downstream_utility": 0.35,
}

CONDITION_ORDER = ["None", "Infer", "Both", "Target"]
PAPER_CODEGEN_CONDITIONS = [
    "No-Plan",
    "Direct-Prompt",
    "None",
    "Infer",
    "Target",
    "Both",
    "Upper-Bound",
]


@dataclass(frozen=True)
class ModelVariant:
    directory: str
    family: str
    condition: str
    checkpoint_name: str
    paper_label: str
    active_for_paper: bool = True

    @property
    def output_dir(self) -> Path:
        return DIVERSITY_OUTPUT_ROOT / self.directory

    @property
    def checkpoint_path(self) -> Path:
        return HF_CHECKPOINT_ROOT / self.checkpoint_name


def _variant(directory: str, family: str, condition: str, checkpoint_name: Optional[str] = None) -> ModelVariant:
    checkpoint_name = checkpoint_name or directory
    return ModelVariant(
        directory=directory,
        family=family,
        condition=condition,
        checkpoint_name=checkpoint_name,
        paper_label=f"{family}-{condition}",
    )


PAPER_MODEL_VARIANTS: Tuple[ModelVariant, ...] = (
    _variant("Q4-I-None", "Q4-I", "None"),
    _variant("Q4-I-Infer", "Q4-I", "Infer"),
    _variant("Q4-I-Both", "Q4-I", "Both"),
    _variant("Q4-I-Target", "Q4-I", "Target"),
    _variant("Q303-I-None", "Q303-I", "None"),
    _variant("Q303-I-Infer", "Q303-I", "Infer"),
    _variant("Q303-I-Both", "Q303-I", "Both"),
    _variant("Q303-I-Target", "Q303-I", "Target"),
    _variant("G4-I-None", "G3-4B-I", "None"),
    _variant("G4-I-Infer", "G3-4B-I", "Infer"),
    _variant("G4-I-Both", "G3-4B-I", "Both"),
    _variant("G4-I-Target", "G3-4B-I", "Target"),
    _variant("G27-I-None", "G3-27B-I", "None"),
    _variant("G27-I-Infer", "G3-27B-I", "Infer"),
    _variant("G27-I-Both", "G3-27B-I", "Both"),
    _variant("G27-I-Target", "G3-27B-I", "Target"),
    _variant("L3.2-3B-I-None", "L3.2-3B-I", "None"),
    _variant("L3.2-3B-I-Infer", "L3.2-3B-I", "Infer"),
    _variant("L3.2-3B-I-Both", "L3.2-3B-I", "Both"),
    _variant("L3.2-3B-I-Target", "L3.2-3B-I", "Target"),
    _variant("L3.1-70B-I-None", "L3.1-70B-I", "None"),
    _variant("L3.1-70B-I-Infer", "L3.1-70B-I", "Infer"),
    _variant("L3.1-70B-I-Both", "L3.1-70B-I", "Both"),
    _variant("L3.1-70B-I-Target", "L3.1-70B-I", "Target"),
)

_BY_DIRECTORY: Dict[str, ModelVariant] = {variant.directory: variant for variant in PAPER_MODEL_VARIANTS}


def paper_model_directories() -> List[str]:
    return [variant.directory for variant in PAPER_MODEL_VARIANTS if variant.active_for_paper]


def paper_variants() -> List[ModelVariant]:
    return [variant for variant in PAPER_MODEL_VARIANTS if variant.active_for_paper]


def model_by_directory(directory: str) -> Optional[ModelVariant]:
    return _BY_DIRECTORY.get(directory)


def parse_family_condition(directory: str) -> Tuple[str, str]:
    variant = model_by_directory(directory)
    if variant is not None:
        return variant.family, variant.condition
    for condition in CONDITION_ORDER:
        suffix = f"-{condition}"
        if directory.endswith(suffix):
            return directory[: -len(suffix)], condition
    return directory, "unknown"


def dataset_pickle(split: str, kind: str) -> Path:
    if kind not in {"infer", "target"}:
        raise ValueError(f"kind must be 'infer' or 'target', got {kind!r}")
    return DATASET_ROOT / f"{split}_{kind}.pkl"


def iter_existing_paper_output_dirs(base_dir: Path = DIVERSITY_OUTPUT_ROOT) -> Iterable[Path]:
    for directory in paper_model_directories():
        path = base_dir / directory
        if path.is_dir():
            yield path

