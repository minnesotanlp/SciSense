#!/usr/bin/env python3
"""
LLM-as-Judge evaluation over Q* generation/input directories.

Supports both real scoring and a prompt-preparation verification mode that does
not instantiate the judge model.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .llm_judge_prompting import (
    DIR_RE_DEFAULT,
    GEN_RE,
    INP_RE,
    RUBRIC_FIELDS,
    SYSTEM_PROMPT,
    compute_overall,
    extract_score,
    json_hash,
    load_template,
    render_prompt_template,
    split_rendered_prompt,
    truncate_head_tail,
)

try:
    from eval.common.paper_registry import DEFAULT_JUDGE_MODEL_PATH
except Exception:
    from common.paper_registry import DEFAULT_JUDGE_MODEL_PATH


DEFAULT_BASE_DIR = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs")
DEFAULT_MODEL_PATH = DEFAULT_JUDGE_MODEL_PATH
DEFAULT_TEMPLATE_PATH = DEFAULT_BASE_DIR / "new_judge_prompt.jinja"


@dataclass
class Instance:
    directory: str
    generation_path: Path
    input_path: Path
    x_id: str
    doc_type: str
    sample_id: int

    @property
    def instance_key(self) -> str:
        return f"{self.x_id}_{self.doc_type}_s{self.sample_id}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def discover_dirs(base_dir: Path, dir_regex: str) -> List[Path]:
    pat = re.compile(dir_regex)
    dirs = [p for p in base_dir.iterdir() if p.is_dir() and pat.match(p.name)]
    return sorted(dirs, key=lambda p: p.name)


def collect_instances(target_dir: Path) -> Tuple[List[Instance], List[Dict[str, Any]]]:
    errors: List[Dict[str, Any]] = []
    input_lookup: Dict[Tuple[str, str], Path] = {}

    for p in sorted(target_dir.glob("input_*.txt")):
        match = INP_RE.match(p.name)
        if match:
            input_lookup[(match.group(1), match.group(2))] = p

    instances: List[Instance] = []
    for p in sorted(target_dir.glob("generation_*_sample*.txt")):
        match = GEN_RE.match(p.name)
        if not match:
            continue
        x_id, doc_type, sample_id_s = match.group(1), match.group(2), match.group(3)
        input_path = input_lookup.get((x_id, doc_type))
        if input_path is None:
            errors.append(
                {
                    "timestamp": utc_now(),
                    "status": "missing_input",
                    "directory": target_dir.name,
                    "generation_file": str(p),
                    "x": x_id,
                    "doc_type": doc_type,
                    "sample_id": int(sample_id_s),
                    "message": "No matching input file for generation key (x, doc_type).",
                }
            )
            continue
        instances.append(
            Instance(
                directory=target_dir.name,
                generation_path=p,
                input_path=input_path,
                x_id=x_id,
                doc_type=doc_type,
                sample_id=int(sample_id_s),
            )
        )
    return instances, errors


def batched(seq: List[Instance], n: int) -> Iterable[List[Instance]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def make_chat_prompt(tokenizer: Any, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_instance_payload(
    inst: Instance,
    tokenizer: Any,
    max_input_tokens: int,
    max_generation_tokens: int,
    template_text: str,
    template_path: Path,
    template_hash: str,
) -> Dict[str, Any]:
    input_text_raw = inst.input_path.read_text(encoding="utf-8", errors="replace")
    generation_text_raw = inst.generation_path.read_text(encoding="utf-8", errors="replace")

    input_text, input_tok_count, input_trunc = truncate_head_tail(
        input_text_raw,
        tokenizer,
        max_input_tokens,
    )
    generation_text, gen_tok_count, gen_trunc = truncate_head_tail(
        generation_text_raw,
        tokenizer,
        max_generation_tokens,
    )

    rendered_prompt = render_prompt_template(
        template_text=template_text,
        input_prompt=input_text,
        proposal=generation_text,
    )
    rubric_prompts = split_rendered_prompt(rendered_prompt)
    return {
        "inst": inst,
        "input_tokens_raw": input_tok_count,
        "generation_tokens_raw": gen_tok_count,
        "input_truncated": input_trunc,
        "generation_truncated": gen_trunc,
        "rendered_prompt_hash": json_hash(rendered_prompt),
        "prompt_template_path": str(template_path),
        "prompt_template_hash": template_hash,
        "rubric_prompts": rubric_prompts,
    }


def build_prepare_row(payload: Dict[str, Any], rubric_prompt: Any, chat_prompt: str) -> Dict[str, Any]:
    inst = payload["inst"]
    return {
        "timestamp": utc_now(),
        "status": "prepared",
        "directory": inst.directory,
        "x": inst.x_id,
        "doc_type": inst.doc_type,
        "sample_id": inst.sample_id,
        "instance_key": inst.instance_key,
        "rubric_field": rubric_prompt.field_name,
        "rubric_label": rubric_prompt.label,
        "generation_file": str(inst.generation_path),
        "input_file": str(inst.input_path),
        "input_tokens_raw": payload["input_tokens_raw"],
        "generation_tokens_raw": payload["generation_tokens_raw"],
        "input_truncated": payload["input_truncated"],
        "generation_truncated": payload["generation_truncated"],
        "prompt_template_path": payload["prompt_template_path"],
        "prompt_template_hash": payload["prompt_template_hash"],
        "rendered_prompt_hash": payload["rendered_prompt_hash"],
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": rubric_prompt.user_prompt,
        "chat_prompt": chat_prompt,
        "prompt_hash": json_hash(chat_prompt),
    }


def evaluate_batch(
    llm: Any,
    tokenizer: Any,
    batch_payloads: List[Dict[str, Any]],
    sampling_params: Any,
    repair_sampling_params: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    batch_prompts: List[str] = []
    rubric_payloads: List[Dict[str, Any]] = []
    for payload in batch_payloads:
        for rubric_prompt in payload["rubric_prompts"]:
            chat_prompt = make_chat_prompt(tokenizer, rubric_prompt.user_prompt)
            batch_prompts.append(chat_prompt)
            rubric_payloads.append(
                {
                    "instance": payload["inst"],
                    "field_name": rubric_prompt.field_name,
                    "label": rubric_prompt.label,
                    "chat_prompt": chat_prompt,
                }
            )

    outputs = llm.generate(batch_prompts, sampling_params=sampling_params, use_tqdm=False)

    grouped: Dict[str, Dict[str, Any]] = {}
    failed_keys = set()
    errors: List[Dict[str, Any]] = []
    for payload, output in zip(rubric_payloads, outputs):
        inst = payload["instance"]
        key = inst.instance_key
        if key in failed_keys:
            continue
        state = grouped.setdefault(
            key,
            {
                "inst": inst,
                "scores": {},
                "raw_item_responses": {},
                "prompt_hashes": {},
            },
        )

        raw_text = output.outputs[0].text if output.outputs else ""
        ok, reason, score = extract_score(raw_text)
        if not ok:
            repair_user_prompt = (
                "Your previous answer was invalid. Return only one score tag in the form "
                "<score>N</score> where N is an integer from 1 to 5.\n\n"
                f"Invalid response:\n{raw_text}"
            )
            repair_chat_prompt = make_chat_prompt(tokenizer, repair_user_prompt)
            repair_output = llm.generate([repair_chat_prompt], sampling_params=repair_sampling_params, use_tqdm=False)[0]
            raw_text = repair_output.outputs[0].text if repair_output.outputs else ""
            ok, reason, score = extract_score(raw_text)

        if not ok:
            errors.append(
                {
                    "timestamp": utc_now(),
                    "status": "invalid_output",
                    "reason": reason,
                    "failed_rubric_field": payload["field_name"],
                    "directory": inst.directory,
                    "x": inst.x_id,
                    "doc_type": inst.doc_type,
                    "sample_id": inst.sample_id,
                    "instance_key": inst.instance_key,
                    "generation_file": str(inst.generation_path),
                    "input_file": str(inst.input_path),
                    "raw_response": raw_text,
                }
            )
            grouped.pop(key, None)
            failed_keys.add(key)
            continue

        state["scores"][payload["field_name"]] = score
        state["raw_item_responses"][payload["field_name"]] = raw_text
        state["prompt_hashes"][payload["field_name"]] = json_hash(payload["chat_prompt"])

    rows: List[Dict[str, Any]] = []
    for payload in batch_payloads:
        inst = payload["inst"]
        state = grouped.get(inst.instance_key)
        if state is None:
            continue
        scores = state["scores"]
        if len(scores) != len(RUBRIC_FIELDS):
            errors.append(
                {
                    "timestamp": utc_now(),
                    "status": "invalid_output",
                    "reason": "missing_rubric_scores",
                    "directory": inst.directory,
                    "x": inst.x_id,
                    "doc_type": inst.doc_type,
                    "sample_id": inst.sample_id,
                    "instance_key": inst.instance_key,
                    "generation_file": str(inst.generation_path),
                    "input_file": str(inst.input_path),
                    "raw_response": state["raw_item_responses"],
                }
            )
            continue

        row = {
            "timestamp": utc_now(),
            "status": "ok",
            "directory": inst.directory,
            "x": inst.x_id,
            "doc_type": inst.doc_type,
            "sample_id": inst.sample_id,
            "instance_key": inst.instance_key,
            "generation_file": str(inst.generation_path),
            "input_file": str(inst.input_path),
            "input_tokens_raw": payload["input_tokens_raw"],
            "generation_tokens_raw": payload["generation_tokens_raw"],
            "input_truncated": payload["input_truncated"],
            "generation_truncated": payload["generation_truncated"],
            "prompt_template_path": payload["prompt_template_path"],
            "prompt_template_hash": payload["prompt_template_hash"],
            "rendered_prompt_hash": payload["rendered_prompt_hash"],
            "prompt_hashes": state["prompt_hashes"],
            "raw_item_responses": state["raw_item_responses"],
            "overall_score": compute_overall(scores),
        }
        row.update(scores)
        rows.append(row)
    return rows, errors


def run_prepare_only(
    args: argparse.Namespace,
    tokenizer: Any,
    template_text: str,
    template_hash: str,
    target_dirs: List[Path],
    all_instances: List[Instance],
    collected_errors: List[Dict[str, Any]],
) -> None:
    prompts_path = args.prepared_prompts_jsonl or (args.base_dir / "llm_judge_prepared_prompts.jsonl")
    metadata_path = args.prepared_prompts_metadata_json or (args.base_dir / "llm_judge_prepared_prompts_metadata.json")

    prepared_count = 0
    with prompts_path.open("w", encoding="utf-8") as fp:
        for inst in all_instances:
            payload = build_instance_payload(
                inst=inst,
                tokenizer=tokenizer,
                max_input_tokens=args.max_input_tokens,
                max_generation_tokens=args.max_generation_tokens,
                template_text=template_text,
                template_path=args.prompt_template,
                template_hash=template_hash,
            )
            for rubric_prompt in payload["rubric_prompts"]:
                chat_prompt = make_chat_prompt(tokenizer, rubric_prompt.user_prompt)
                fp.write(json.dumps(build_prepare_row(payload, rubric_prompt, chat_prompt), ensure_ascii=False) + "\n")
                prepared_count += 1

    metadata = {
        "timestamp_utc": utc_now(),
        "mode": "prepare_prompts_only",
        "base_dir": str(args.base_dir),
        "model_path": str(args.model_path),
        "prompt_template_path": str(args.prompt_template),
        "prompt_template_hash": template_hash,
        "target_directories": [d.name for d in target_dirs],
        "directory_count": len(target_dirs),
        "requested_pairs": len(all_instances),
        "prepared_prompt_count": prepared_count,
        "prepared_prompts_jsonl": str(prompts_path),
        "startup_error_count": len(collected_errors),
        "truncation": {
            "policy": "head_tail",
            "max_input_tokens": args.max_input_tokens,
            "max_generation_tokens": args.max_generation_tokens,
        },
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote prepared prompts: {prompts_path}")
    print(f"Wrote metadata: {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--prompt-template", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--dir-regex", type=str, default=DIR_RE_DEFAULT)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=50000)
    parser.add_argument("--max-generation-tokens", type=int, default=70000)
    parser.add_argument("--repair-max-tokens", type=int, default=32)
    parser.add_argument("--output-max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=245760)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-num-batched-tokens", type=int, default=98304)
    parser.add_argument("--prepare-prompts-only", action="store_true", default=False)
    parser.add_argument("--scores-jsonl", type=Path, default=None)
    parser.add_argument("--errors-jsonl", type=Path, default=None)
    parser.add_argument("--metadata-json", type=Path, default=None)
    parser.add_argument("--prepared-prompts-jsonl", type=Path, default=None)
    parser.add_argument("--prepared-prompts-metadata-json", type=Path, default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    target_dirs = discover_dirs(args.base_dir, args.dir_regex)
    all_instances: List[Instance] = []
    collected_errors: List[Dict[str, Any]] = []
    for d in target_dirs:
        instances, errs = collect_instances(d)
        all_instances.extend(instances)
        collected_errors.extend(errs)

    if args.max_pairs and args.max_pairs > 0:
        all_instances = all_instances[: args.max_pairs]

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=False)
    template_text, template_hash = load_template(args.prompt_template)

    if args.prepare_prompts_only:
        run_prepare_only(args, tokenizer, template_text, template_hash, target_dirs, all_instances, collected_errors)
        return

    from vllm import LLM, SamplingParams

    scores_path = args.scores_jsonl or (args.base_dir / "llm_judge_instance_scores.jsonl")
    errors_path = args.errors_jsonl or (args.base_dir / "llm_judge_instance_errors.jsonl")
    metadata_path = args.metadata_json or (args.base_dir / "llm_judge_run_metadata.json")

    llm = LLM(
        model=str(args.model_path),
        tokenizer=str(args.model_path),
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        trust_remote_code=False,
        seed=args.seed,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.output_max_tokens,
    )
    repair_sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.repair_max_tokens,
    )

    processed = 0
    with scores_path.open("w", encoding="utf-8") as fs, errors_path.open("w", encoding="utf-8") as fe:
        for err in collected_errors:
            fe.write(json.dumps(err, ensure_ascii=False) + "\n")

        for batch in batched(all_instances, args.batch_size):
            batch_payloads = [
                build_instance_payload(
                    inst=inst,
                    tokenizer=tokenizer,
                    max_input_tokens=args.max_input_tokens,
                    max_generation_tokens=args.max_generation_tokens,
                    template_text=template_text,
                    template_path=args.prompt_template,
                    template_hash=template_hash,
                )
                for inst in batch
            ]
            rows, errors = evaluate_batch(
                llm=llm,
                tokenizer=tokenizer,
                batch_payloads=batch_payloads,
                sampling_params=sampling_params,
                repair_sampling_params=repair_sampling_params,
            )
            for row in rows:
                fs.write(json.dumps(row, ensure_ascii=False) + "\n")
                processed += 1
            for err in errors:
                fe.write(json.dumps(err, ensure_ascii=False) + "\n")

    metadata = {
        "timestamp_utc": utc_now(),
        "base_dir": str(args.base_dir),
        "model_path": str(args.model_path),
        "prompt_template_path": str(args.prompt_template),
        "prompt_template_hash": template_hash,
        "target_directories": [d.name for d in target_dirs],
        "directory_count": len(target_dirs),
        "requested_pairs": len(all_instances),
        "scores_jsonl": str(scores_path),
        "errors_jsonl": str(errors_path),
        "score_scale": "1-5 integer",
        "rubric_fields": [field for field, _ in RUBRIC_FIELDS],
        "overall_score_method": "rounded_arithmetic_mean",
        "vllm": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "batch_size": args.batch_size,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "seed": args.seed,
        },
        "truncation": {
            "policy": "head_tail",
            "max_input_tokens": args.max_input_tokens,
            "max_generation_tokens": args.max_generation_tokens,
        },
        "processed_ok_count": processed,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote scores: {scores_path}")
    print(f"Wrote errors: {errors_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()
