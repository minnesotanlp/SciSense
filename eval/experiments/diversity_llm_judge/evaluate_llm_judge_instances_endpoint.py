#!/usr/bin/env python3
"""
Backup LLM-as-Judge evaluator using a hosted vLLM OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib import error, request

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
DEFAULT_TOKENIZER_SOURCE = str(DEFAULT_JUDGE_MODEL_PATH)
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

    @property
    def resume_key(self) -> str:
        return f"{self.directory}|{self.x_id}|{self.doc_type}|{self.sample_id}"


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


def post_chat_completion(
    endpoint: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout_seconds: float,
) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url=url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {api_key}")
    with request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def fetch_v1_models(endpoint: str, api_key: str, timeout_seconds: float) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/v1/models"
    req = request.Request(url=url, method="GET")
    req.add_header("Authorization", f"Bearer {api_key}")
    with request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def resolve_served_model(requested_model: str, served_models: List[str]) -> str:
    if not served_models:
        raise RuntimeError("No models returned by /v1/models.")
    if requested_model == "auto":
        return served_models[0]
    if requested_model in served_models:
        return requested_model

    candidates = []
    for model_id in served_models:
        if model_id.endswith(requested_model) or Path(model_id).name == requested_model or requested_model in model_id:
            candidates.append(model_id)
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        "Requested model was not found on server. "
        f"requested='{requested_model}' served={served_models}"
    )


def extract_assistant_text(resp_obj: Dict[str, Any]) -> str:
    choices = resp_obj.get("choices", [])
    if not choices:
        return ""
    msg = choices[0].get("message", {})
    content = msg.get("content", "")
    if isinstance(content, list):
        parts = []
        for chunk in content:
            if isinstance(chunk, dict) and chunk.get("type") == "text":
                parts.append(chunk.get("text", ""))
        return "".join(parts)
    if isinstance(content, str):
        return content
    return str(content)


def load_completed_resume_keys(scores_path: Path) -> Set[str]:
    done: Set[str] = set()
    if not scores_path.exists():
        return done
    with scores_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") != "ok":
                continue
            key = f"{row.get('directory')}|{row.get('x')}|{row.get('doc_type')}|{row.get('sample_id')}"
            done.add(key)
    return done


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

    input_text, input_tok_raw, input_trunc = truncate_head_tail(input_text_raw, tokenizer, max_input_tokens)
    generation_text, gen_tok_raw, gen_trunc = truncate_head_tail(generation_text_raw, tokenizer, max_generation_tokens)

    rendered_prompt = render_prompt_template(
        template_text=template_text,
        input_prompt=input_text,
        proposal=generation_text,
    )
    rubric_prompts = split_rendered_prompt(rendered_prompt)
    return {
        "inst": inst,
        "input_tokens_raw": input_tok_raw,
        "generation_tokens_raw": gen_tok_raw,
        "input_truncated": input_trunc,
        "generation_truncated": gen_trunc,
        "prompt_template_path": str(template_path),
        "prompt_template_hash": template_hash,
        "rendered_prompt_hash": json_hash(rendered_prompt),
        "rubric_prompts": rubric_prompts,
    }


def evaluate_one(
    inst: Instance,
    endpoint: str,
    api_key: str,
    model: str,
    tokenizer: Any,
    max_input_tokens: int,
    max_generation_tokens: int,
    output_max_tokens: int,
    timeout_seconds: float,
    max_retries: int,
    template_text: str,
    template_path: Path,
    template_hash: str,
) -> Dict[str, Any]:
    t0 = time.time()
    payload = build_instance_payload(
        inst=inst,
        tokenizer=tokenizer,
        max_input_tokens=max_input_tokens,
        max_generation_tokens=max_generation_tokens,
        template_text=template_text,
        template_path=template_path,
        template_hash=template_hash,
    )

    scores: Dict[str, int] = {}
    raw_item_responses: Dict[str, str] = {}
    prompt_hashes: Dict[str, str] = {}

    for rubric_prompt in payload["rubric_prompts"]:
        prompt_hash = json_hash(f"{SYSTEM_PROMPT}\n\n{rubric_prompt.user_prompt}")
        prompt_hashes[rubric_prompt.field_name] = prompt_hash

        request_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rubric_prompt.user_prompt},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": output_max_tokens,
        }

        last_exc: Optional[str] = None
        raw_text = ""
        for attempt in range(max_retries + 1):
            try:
                resp_obj = post_chat_completion(endpoint, api_key, request_payload, timeout_seconds)
                raw_text = extract_assistant_text(resp_obj)
                ok, reason, score = extract_score(raw_text)
                if ok:
                    scores[rubric_prompt.field_name] = score
                    raw_item_responses[rubric_prompt.field_name] = raw_text
                    break

                repair_payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "Your previous answer was invalid. Return only one score tag in the form "
                                "<score>N</score> where N is an integer from 1 to 5.\n\n"
                                f"Invalid response:\n{raw_text}"
                            ),
                        },
                    ],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 32,
                }
                resp_obj = post_chat_completion(endpoint, api_key, repair_payload, timeout_seconds)
                raw_text = extract_assistant_text(resp_obj)
                ok, reason, score = extract_score(raw_text)
                if ok:
                    scores[rubric_prompt.field_name] = score
                    raw_item_responses[rubric_prompt.field_name] = raw_text
                    break
                last_exc = f"invalid_output:{reason}"
            except (error.HTTPError, error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_exc = f"{type(e).__name__}: {e}"

            if attempt < max_retries:
                time.sleep((2**attempt) + random.uniform(0.0, 0.3))
        else:
            return {
                "timestamp": utc_now(),
                "status": "invalid_output",
                "reason": last_exc or "unknown_failure",
                "failed_rubric_field": rubric_prompt.field_name,
                "directory": inst.directory,
                "x": inst.x_id,
                "doc_type": inst.doc_type,
                "sample_id": inst.sample_id,
                "instance_key": inst.instance_key,
                "generation_file": str(inst.generation_path),
                "input_file": str(inst.input_path),
                "raw_response": raw_text,
                "latency_seconds": round(time.time() - t0, 3),
            }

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
        "prompt_hashes": prompt_hashes,
        "raw_item_responses": raw_item_responses,
        "overall_score": compute_overall(scores),
        "latency_seconds": round(time.time() - t0, 3),
    }
    row.update(scores)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--endpoint", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tokenizer-source", type=str, default=DEFAULT_TOKENIZER_SOURCE)
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--prompt-template", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--dir-regex", type=str, default=DIR_RE_DEFAULT)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=50000)
    parser.add_argument("--max-generation-tokens", type=int, default=70000)
    parser.add_argument("--output-max-tokens", type=int, default=32)
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument("--submit-window", type=int, default=512)
    parser.add_argument("--request-timeout-s", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--batch-log-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--scores-jsonl", type=Path, default=None)
    parser.add_argument("--errors-jsonl", type=Path, default=None)
    parser.add_argument("--metadata-json", type=Path, default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    scores_path = args.scores_jsonl or (args.base_dir / "llm_judge_instance_scores_endpoint.jsonl")
    errors_path = args.errors_jsonl or (args.base_dir / "llm_judge_instance_errors_endpoint.jsonl")
    metadata_path = args.metadata_json or (args.base_dir / "llm_judge_run_metadata_endpoint.json")

    models_resp = fetch_v1_models(args.endpoint, args.api_key, args.request_timeout_s)
    served_models = [m.get("id") for m in models_resp.get("data", []) if isinstance(m, dict)]
    resolved_model = resolve_served_model(args.model, served_models)
    if resolved_model != args.model:
        print(f"Resolved model '{args.model}' -> '{resolved_model}'")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_source, trust_remote_code=True)
    template_text, template_hash = load_template(args.prompt_template)

    target_dirs = discover_dirs(args.base_dir, args.dir_regex)
    all_instances: List[Instance] = []
    startup_errors: List[Dict[str, Any]] = []
    for d in target_dirs:
        instances, errs = collect_instances(d)
        all_instances.extend(instances)
        startup_errors.extend(errs)

    if args.max_pairs and args.max_pairs > 0:
        all_instances = all_instances[: args.max_pairs]

    completed_keys: Set[str] = set()
    if args.resume:
        completed_keys = load_completed_resume_keys(scores_path)
        all_instances = [inst for inst in all_instances if inst.resume_key not in completed_keys]

    lock = threading.Lock()
    done = 0
    ok_count = 0
    err_count = len(startup_errors)
    t_start = time.time()

    with errors_path.open("a", encoding="utf-8") as fe:
        for row in startup_errors:
            fe.write(json.dumps(row, ensure_ascii=False) + "\n")

    with scores_path.open("a", encoding="utf-8") as fs, errors_path.open("a", encoding="utf-8") as fe:
        with cf.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            pending: Dict[cf.Future, Instance] = {}

            def submit(inst: Instance) -> None:
                future = ex.submit(
                    evaluate_one,
                    inst=inst,
                    endpoint=args.endpoint,
                    api_key=args.api_key,
                    model=resolved_model,
                    tokenizer=tokenizer,
                    max_input_tokens=args.max_input_tokens,
                    max_generation_tokens=args.max_generation_tokens,
                    output_max_tokens=args.output_max_tokens,
                    timeout_seconds=args.request_timeout_s,
                    max_retries=args.max_retries,
                    template_text=template_text,
                    template_path=args.prompt_template,
                    template_hash=template_hash,
                )
                pending[future] = inst

            idx = 0
            while idx < len(all_instances) or pending:
                while idx < len(all_instances) and len(pending) < args.submit_window:
                    submit(all_instances[idx])
                    idx += 1

                if not pending:
                    continue

                done_set, _ = cf.wait(pending.keys(), return_when=cf.FIRST_COMPLETED)
                for future in done_set:
                    inst = pending.pop(future)
                    try:
                        row = future.result()
                    except Exception as e:  # noqa: BLE001
                        row = {
                            "timestamp": utc_now(),
                            "status": "exception",
                            "reason": f"{type(e).__name__}: {e}",
                            "directory": inst.directory,
                            "x": inst.x_id,
                            "doc_type": inst.doc_type,
                            "sample_id": inst.sample_id,
                            "instance_key": inst.instance_key,
                            "generation_file": str(inst.generation_path),
                            "input_file": str(inst.input_path),
                        }

                    with lock:
                        if row.get("status") == "ok":
                            fs.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fs.flush()
                            ok_count += 1
                        else:
                            fe.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fe.flush()
                            err_count += 1
                        done += 1
                        if done % args.batch_log_every == 0:
                            elapsed = time.time() - t_start
                            rate = done / max(elapsed, 1e-6)
                            print(
                                f"Completed {done}/{len(all_instances)} | ok={ok_count} err={err_count} | "
                                f"{rate:.2f} inst/s"
                            )

    metadata = {
        "timestamp_utc": utc_now(),
        "base_dir": str(args.base_dir),
        "endpoint": args.endpoint,
        "model_requested": args.model,
        "model_resolved": resolved_model,
        "tokenizer_source": args.tokenizer_source,
        "prompt_template_path": str(args.prompt_template),
        "prompt_template_hash": template_hash,
        "target_directories": [d.name for d in target_dirs],
        "directory_count": len(target_dirs),
        "requested_pairs_after_resume": len(all_instances),
        "resume_enabled": bool(args.resume),
        "resume_precompleted_count": len(completed_keys),
        "scores_jsonl": str(scores_path),
        "errors_jsonl": str(errors_path),
        "score_scale": "1-5 integer",
        "rubric_fields": [field for field, _ in RUBRIC_FIELDS],
        "overall_score_method": "rounded_arithmetic_mean",
        "truncation": {
            "policy": "head_tail",
            "max_input_tokens": args.max_input_tokens,
            "max_generation_tokens": args.max_generation_tokens,
        },
        "concurrency": {
            "max_workers": args.max_workers,
            "submit_window": args.submit_window,
            "request_timeout_s": args.request_timeout_s,
            "max_retries": args.max_retries,
        },
        "processed_ok_count": ok_count,
        "processed_error_count": err_count,
        "elapsed_seconds": round(time.time() - t_start, 3),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote scores: {scores_path}")
    print(f"Wrote errors: {errors_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()
