#!/usr/bin/env python3
"""
Shared prompt construction helpers for the LLM judge pipeline.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from jinja2 import Environment, StrictUndefined


SYSTEM_PROMPT = "Return only <score>1</score> through <score>5</score>."

DIR_RE_DEFAULT = r"^Q\d+(?:-I)?-(?:Both|Infer|Target|None)$"
GEN_RE = re.compile(r"^generation_(\d+)_(infer|target)_sample(\d+)\.txt$")
INP_RE = re.compile(r"^input_(\d+)_(infer|target)\.txt$")
ITEM_BLOCK_RE = re.compile(r"(?s)<item>\s*(.*?)\s*</item>")
SCORE_TAG_RE = re.compile(r"^\s*<score>\s*([1-5])\s*</score>\s*$", re.DOTALL)

RUBRIC_FIELDS: Sequence[Tuple[str, str]] = (
    ("novelty_differentiation", "Novelty & Differentiation"),
    ("significance_potential_contribution", "Significance & Potential Contribution"),
    ("grounding_prior_work_citation_integrity", "Grounding in Prior Work & Citation Integrity"),
    ("conceptual_soundness_plausibility", "Conceptual Soundness & Plausibility"),
    ("methodological_rigor_falsifiability", "Methodological Rigor & Falsifiability"),
    ("feasibility_scope_management", "Feasibility & Scope Management"),
    ("sensemaking_iterative_knowledge_development", "Sensemaking & Iterative Knowledge Development"),
    ("clarity_structure_reproducibility", "Clarity, Structure, and Reproducibility"),
)


@dataclass(frozen=True)
class RubricPrompt:
    field_name: str
    label: str
    user_prompt: str


def json_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def truncate_head_tail(
    text: str,
    tokenizer: Any,
    max_tokens: int,
    marker: str = "\n\n[...TRUNCATED...]\n\n",
) -> Tuple[str, int, bool]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    n = len(ids)
    if n <= max_tokens:
        return text, n, False

    head_n = max_tokens // 2
    tail_n = max_tokens - head_n
    head = tokenizer.decode(ids[:head_n], skip_special_tokens=True)
    tail = tokenizer.decode(ids[-tail_n:], skip_special_tokens=True)
    return f"{head}{marker}{tail}", n, True


def compute_overall(scores: Dict[str, int]) -> int:
    total = sum(scores[field] for field, _ in RUBRIC_FIELDS)
    return round(total / len(RUBRIC_FIELDS))


def extract_score(text: str) -> Tuple[bool, str | None, int | None]:
    match = SCORE_TAG_RE.match(text)
    if not match:
        return False, "invalid_score_tag", None
    return True, None, int(match.group(1))


def load_template(path: Path) -> Tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    return raw, json_hash(raw)


def render_prompt_template(template_text: str, input_prompt: str, proposal: str) -> str:
    env = Environment(undefined=StrictUndefined, autoescape=False)
    template = env.from_string(template_text)
    return template.render(input_prompt=input_prompt, proposal=proposal)


def split_rendered_prompt(rendered_prompt: str) -> List[RubricPrompt]:
    matches = list(ITEM_BLOCK_RE.finditer(rendered_prompt))
    if len(matches) != len(RUBRIC_FIELDS):
        raise ValueError(
            f"Expected {len(RUBRIC_FIELDS)} rubric items in rendered prompt, found {len(matches)}."
        )

    prefix = rendered_prompt[: matches[0].start()]
    suffix = rendered_prompt[matches[-1].end() :]
    prompts: List[RubricPrompt] = []
    for (field_name, label), match in zip(RUBRIC_FIELDS, matches):
        item_text = match.group(0).strip()
        prompts.append(
            RubricPrompt(
                field_name=field_name,
                label=label,
                user_prompt=f"{prefix}{item_text}{suffix}",
            )
        )
    return prompts

