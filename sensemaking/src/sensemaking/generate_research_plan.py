from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import textwrap

import json

if TYPE_CHECKING:
    from .async_llm_client import AsyncLLMClient

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    yaml = None

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    def load_dotenv(*args, **kwargs):
        return False

try:
    from openai import OpenAI
except ModuleNotFoundError as import_error:  # pragma: no cover - optional dependency
    OpenAI = None
    OPENAI_IMPORT_ERROR = import_error
else:
    OPENAI_IMPORT_ERROR = None

from .config import AppConfig

PROMPT_FILES = {
    "target": "research_plan_target.txt",
    "infer": "research_plan_infer.txt",
}

STRUCTURE_PROMPT_FILE = "research_plan_target_structure.txt"

def get_paper_location(base_path: Path, paper_id: int) -> Path:
    x_string = f"{int(paper_id)//(250*250)}"
    y_string = f"{int(paper_id)//(250)}"
    dir_path = base_path / x_string / y_string
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

def load_synopsis(path: Path, source: str) -> Tuple[str, str]:
    text = path.read_text(encoding="utf-8").strip()
    lines = text.splitlines()
    if not lines:
        return path.stem, ""
    title = lines[0].lstrip("#").strip() or path.stem
    body: str
    if source == "streamlined":
        try:
            idx = lines.index("## Streamlined Synopsis")
            body_lines = lines[idx + 1 :]
        except ValueError:
            body_lines = lines[1:]
        body = "\n".join(line.strip() for line in body_lines).strip()
    else:
        segments: List[str] = []
        current_section: Optional[str] = None
        section_lines: Dict[str, List[str]] = {}
        for line in lines[1:]:
            if line.startswith("## "):
                current_section = line[3:].strip()
                section_lines.setdefault(current_section, [])
            elif current_section:
                section_lines[current_section].append(line.rstrip())
        prioritized = ("Summary", "Key Contributions", "Research Gaps", "Abstract")
        for section in prioritized:
            content = section_lines.get(section)
            if content:
                section_text = "\n".join(content).strip()
                if section_text:
                    segments.append(f"{section}:\n{section_text}")
        if not segments:
            filtered = [line for line in lines[1:] if not line.startswith("## ")]
            body = "\n".join(filtered).strip()
        else:
            body = "\n\n".join(segments)
    return title, body


def build_cited_synopses(paths: Dict[str, Path], source: str) -> str:
    segments: List[str] = []
    for paper_id, path in sorted(paths.items()):
        title, synopsis = load_synopsis(path, source)
        segment = textwrap.dedent(
            f"""\
            ID {paper_id}: {title}
            {synopsis}
            """
        ).strip()
        segments.append(segment)
    return "\n\n".join(segments)


def load_cited_ids(target_id: str, config: AppConfig) -> List[str]:
    cur_path = Path(config.export.output_root)
    network_path = get_paper_location(cur_path / "network", int(target_id)) / f"{target_id}_citation_network.json"
    if not network_path.exists():
        return []
    with network_path.open("r", encoding="utf-8") as handle:
        network = json.load(handle)
    edges = network.get("edges", [])
    return sorted({edge["target"] for edge in edges if edge.get("source") == target_id})

def resolve_paths(target_id: str, mode: str, notes_source: str, config: AppConfig) -> Tuple[Optional[Path], Dict[str, Path]]:
    cur_path = Path(config.export.output_root)
    note_directories = {
        "streamlined": cur_path / "obsidian_streamlined",
        "full": cur_path / "obsidian",
    }
    notes_dir = note_directories[notes_source]

    target_path: Optional[Path] = None
    if mode == "target":
        target_path = get_paper_location(notes_dir, int(target_id)) / f"{target_id}.md"
        if not target_path.exists():
            raise FileNotFoundError(f"Target paper synopsis missing: {target_path}")

    cited_ids = load_cited_ids(target_id, config)
    if not cited_ids:
        raise ValueError(f"No cited paper synopses found alongside the target paper {target_id}.")

    cited_paths: Dict[str, Path] = {}
    for cited_id in cited_ids:
        path = get_paper_location(notes_dir, int(cited_id)) / f"{cited_id}.md"
        if not path.exists():
            raise FileNotFoundError(f"Cited paper synopsis missing for {cited_id}: {path}")
        cited_paths[cited_id] = path
    return target_path, cited_paths

def create_client(config: AppConfig) -> OpenAI:
    base_url = f"http://localhost:{config.prompts.port}/v1"
    client= OpenAI(base_url=base_url, api_key="")
    return client

def generate_research_plan(target: str, mode: str, notes_source: str, config: AppConfig) -> None:
    """Generate research plan using the provided configuration."""
    target_path, cited_paths = resolve_paths(target, mode, notes_source, config)
    target_title = ""
    target_synopsis = ""
    target_markdown_full = ""
    if mode == "target":
        if target_path is None:
            raise RuntimeError("Target path was not resolved in target mode.")
        target_title, target_synopsis = load_synopsis(target_path, notes_source)
        target_markdown_full = target_path.read_text(encoding="utf-8")
    cited_synopses = build_cited_synopses(cited_paths, notes_source)

    client = create_client(config)

    structure_plan = ""
    if mode == "target":
        structure_template_path = Path(config.prompt_templates_dir) / STRUCTURE_PROMPT_FILE
        if not structure_template_path.exists():
            raise FileNotFoundError(f"Structure prompt template not found: {structure_template_path}")
        structure_template = structure_template_path.read_text(encoding="utf-8")
        cited_id_list = ", ".join(sorted(cited_paths.keys()))
        structure_prompt = structure_template.format(
            target_markdown=target_markdown_full,
            cited_ids=cited_id_list or "None",
        )
        response = client.completions.create(
            model=config.prompts.model,
            prompt=structure_prompt,
            temperature=config.prompts.temperature,
            max_tokens=config.prompts.max_tokens,
        )
        text = response.choices[0].text.strip()
        structure_plan = (text or "").strip()

    prompt_file = PROMPT_FILES[mode]
    prompt_template_path = Path(config.prompt_templates_dir) / prompt_file
    if not prompt_template_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_template_path}")
    prompt_template = prompt_template_path.read_text(encoding="utf-8")

    prompt_kwargs = {
        "target_title": target_title,
        "target_id": target,
        "target_synopsis": target_synopsis,
        "cited_synopses": cited_synopses,
    }
    if mode == "target":
        prompt_kwargs["structure_plan"] = structure_plan

    prompt = prompt_template.format(**prompt_kwargs)

    response = client.completions.create(
        model=config.prompts.model,
        prompt=prompt,
        temperature=config.prompts.temperature,
        max_tokens=config.prompts.max_tokens,
    )
    output_text = response.choices[0].text.strip()
    suffix = "research_plan" if mode == "target" else "inferred_research_plan"
    cur_path = Path(config.export.output_root)
    output_path = get_paper_location(cur_path / suffix / notes_source, int(target)) / f"{target}.md"
    output_path.write_text(output_text, encoding="utf-8")


async def generate_research_plan_async(
    target: str,
    mode: str,
    notes_source: str,
    config: AppConfig,
    client: "AsyncLLMClient",
) -> None:
    """Async version of generate_research_plan using shared AsyncLLMClient.

    Args:
        target: Target paper ID
        mode: "target" or "infer"
        notes_source: "streamlined" or "full"
        config: Application configuration
        client: Shared async LLM client for high-concurrency requests
    """
    target_path, cited_paths = resolve_paths(target, mode, notes_source, config)
    target_title = ""
    target_synopsis = ""
    target_markdown_full = ""
    if mode == "target":
        if target_path is None:
            raise RuntimeError("Target path was not resolved in target mode.")
        target_title, target_synopsis = load_synopsis(target_path, notes_source)
        target_markdown_full = target_path.read_text(encoding="utf-8")
    cited_synopses = build_cited_synopses(cited_paths, notes_source)

    structure_plan = ""
    if mode == "target":
        structure_template_path = Path(config.prompt_templates_dir) / STRUCTURE_PROMPT_FILE
        if not structure_template_path.exists():
            raise FileNotFoundError(f"Structure prompt template not found: {structure_template_path}")
        structure_template = structure_template_path.read_text(encoding="utf-8")
        cited_id_list = ", ".join(sorted(cited_paths.keys()))
        structure_prompt = structure_template.format(
            target_markdown=target_markdown_full,
            cited_ids=cited_id_list or "None",
        )
        response = await client.complete(
            prompt=structure_prompt,
            temperature=config.prompts.temperature,
            max_tokens=config.prompts.max_tokens,
        )
        structure_plan = (response.text or "").strip()

    prompt_file = PROMPT_FILES[mode]
    prompt_template_path = Path(config.prompt_templates_dir) / prompt_file
    if not prompt_template_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_template_path}")
    prompt_template = prompt_template_path.read_text(encoding="utf-8")

    prompt_kwargs = {
        "target_title": target_title,
        "target_id": target,
        "target_synopsis": target_synopsis,
        "cited_synopses": cited_synopses,
    }
    if mode == "target":
        prompt_kwargs["structure_plan"] = structure_plan

    prompt = prompt_template.format(**prompt_kwargs)

    response = await client.complete(
        prompt=prompt,
        temperature=config.prompts.temperature,
        max_tokens=config.prompts.max_tokens,
    )
    output_text = response.text.strip()
    suffix = "research_plan" if mode == "target" else "inferred_research_plan"
    cur_path = Path(config.export.output_root)
    output_path = get_paper_location(cur_path / suffix / notes_source, int(target)) / f"{target}.md"
    output_path.write_text(output_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a research realization plan using cited paper analyses.")
    parser.add_argument("--target", default="368182", help="Target paper ID (default: 368182).")
    parser.add_argument(
        "--mode",
        choices=("target", "infer"),
        default="target",
        help="Generation mode: 'target' uses the target synopsis, 'infer' relies solely on cited papers.",
    )
    parser.add_argument(
        "--notes-source",
        choices=("streamlined", "full"),
        default="streamlined",
        help="Which note set to use for synopses (default: streamlined).",
    )
    parser.add_argument("--config", type=str, help="Path to config file.")
    args = parser.parse_args()

    config = AppConfig.load(args.config or "/home/jmooney/sciphi-prod/sensemaking/config.yaml")
    generate_research_plan(args.target, args.mode, args.notes_source, config)

if __name__ == "__main__":
    main()
