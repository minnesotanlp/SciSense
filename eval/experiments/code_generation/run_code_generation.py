#!/usr/bin/env python3
"""Render and optionally execute code-generation prompts from a manifest."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Dict

try:
    from eval.common.io import iter_jsonl, write_json
    from eval.common.paper_registry import CODEGEN_AGENT, CODEGEN_REASONING_EFFORT
except Exception:
    from common.io import iter_jsonl, write_json
    from common.paper_registry import CODEGEN_AGENT, CODEGEN_REASONING_EFFORT


PROMPT_DIR = Path(__file__).parent / "prompts"


def read_optional(path_s: str) -> str:
    if not path_s:
        return ""
    path = Path(path_s)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def render_prompt(row: Dict[str, object]) -> str:
    system = (PROMPT_DIR / "system.txt").read_text(encoding="utf-8")
    template = (PROMPT_DIR / str(row["prompt_template"])).read_text(encoding="utf-8")
    body = template.format(
        condition=row["condition"],
        research_plan=read_optional(str(row.get("plan_path", ""))),
        cited_context=read_optional(str(row.get("cited_context_path", ""))),
        direct_prompt=read_optional(str(row.get("direct_prompt_path", ""))),
    )
    return system.strip() + "\n\n" + body.strip() + "\n"


def run_command(command_template: str, prompt_path: Path, artifact_dir: Path, row: Dict[str, object]) -> int:
    command = command_template.format(
        prompt_path=str(prompt_path),
        artifact_dir=str(artifact_dir),
        condition=row["condition"],
        set_id=row["set_id"],
    )
    return subprocess.run(shlex.split(command), check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--command-template", default="", help="Optional command. Available fields: {prompt_path}, {artifact_dir}, {condition}, {set_id}.")
    parser.add_argument("--agent", default=CODEGEN_AGENT)
    parser.add_argument("--reasoning-effort", default=CODEGEN_REASONING_EFFORT)
    args = parser.parse_args()

    for row in iter_jsonl(args.manifest):
        artifact_dir = Path(str(row["artifact_dir"]))
        artifact_dir.mkdir(parents=True, exist_ok=True)
        prompt = render_prompt(row)
        prompt_path = artifact_dir / "prompt.md"
        prompt_path.write_text(prompt, encoding="utf-8")
        metadata = dict(row)
        metadata.update({"agent": args.agent, "reasoning_effort": args.reasoning_effort, "web": "disabled"})
        write_json(artifact_dir / "metadata.json", metadata)

        if args.command_template:
            return_code = run_command(args.command_template, prompt_path, artifact_dir, row)
            write_json(artifact_dir / "run_result.json", {"return_code": return_code})
            if return_code != 0:
                raise SystemExit(return_code)
    print(f"Rendered code-generation prompts from {args.manifest}")


if __name__ == "__main__":
    main()

