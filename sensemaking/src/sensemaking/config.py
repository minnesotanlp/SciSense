from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, List

import yaml


@dataclass
class NetworkConfig:
    max_depth: int = 3
    max_papers_per_level: int = 15
    min_citation_count: int = 0


@dataclass
class AnalysisConfig:
    centrality_algorithms: tuple[str, ...] = ("betweenness", "pagerank")
    community_algorithm: str = "louvain"


@dataclass
class PromptConfig:
    model: str = "gpt-5-mini"
    temperature: float = 1.0
    max_tokens: int = 2000
    enabled: bool = True
    port: int = 8000


@dataclass
class VisualizationConfig:
    layout: str = "force-directed"
    node_size_metric: str = "citation_count"
    color_scheme: str = "temporal"
    export_png: bool = True
    export_html: bool = True


@dataclass
class ExportConfig:
    output_root: Path

    def __post_init__(self) -> None:
        if isinstance(self.output_root, str):
            self.output_root = Path(self.output_root)
        self.networks = self.output_root / "networks"
        self.visualizations = self.output_root / "visualizations"
        self.obsidian = self.output_root / "obsidian"
        self.insights = self.output_root / "insights"


@dataclass
class AppConfig:
    network: NetworkConfig
    analysis: AnalysisConfig
    prompts: PromptConfig
    visualization: VisualizationConfig
    export: ExportConfig
    dataset_path: Path
    prompt_templates_dir: Path
    hash_path: Optional[str]
    cited_by_map_path: Optional[str]
    dgx: bool
    citation_direction: str
    paper_ids : List[int]
    max_concurrent_connections: int
    max_research_plans: Optional[int]  # Stop after generating this many research plans (None = unlimited)

    @staticmethod
    def load(config_path: Optional[Path]) -> "AppConfig":
        base_dir = Path(__file__).resolve().parents[2]
        default_output = (base_dir / "outputs").resolve()
        default_dataset = (base_dir / "data" / "ai_papers_for_reasoning.json").resolve()
        default_templates = (base_dir / "prompts").resolve()
        default_config = (base_dir / "config.yaml").resolve()

        data: Dict[str, Any] = {}
        config_dir = base_dir

        resolved_config: Optional[Path] = None
        if config_path:
            resolved_config = config_path if config_path.is_absolute() else (Path.cwd() / config_path).resolve()
        elif default_config.exists():
            resolved_config = default_config

        if resolved_config and resolved_config.exists():
            config_dir = resolved_config.parent
            with resolved_config.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}

        network = NetworkConfig(**data.get("network", {}))
        analysis = AnalysisConfig(**data.get("analysis", {}))
        prompts = PromptConfig(**data.get("prompts", {}))
        visualization = VisualizationConfig(**data.get("visualization", {}))

        export_root = data.get("export", {}).get("root", "./outputs")
        export_job_name = data.get("export", {}).get("job_name", "default_run")
        export_location = os.path.join(export_root, export_job_name)
        export = ExportConfig(export_location)

        dataset_path = _resolve_path(data.get("dataset_path"), default_dataset, config_dir)
        prompt_templates_dir = _resolve_path(data.get("prompt_templates_dir"), default_templates, config_dir)

        hash_path = data.get("hash_path", None)
        cited_by_map_path = data.get("cited_by_map_path", None)
        dgx = data.get("dgx", False)
        citation_direction = data.get("citation_direction", "both")
        paper_ids = data.get("paper_ids", [])
        max_concurrent_connections = data.get("max_concurrent_connections", 100)
        max_research_plans = data.get("max_research_plans", None)

        return AppConfig(
            network=network,
            analysis=analysis,
            prompts=prompts,
            visualization=visualization,
            export=export,
            dataset_path=dataset_path,
            prompt_templates_dir=prompt_templates_dir,
            hash_path=hash_path,
            cited_by_map_path=cited_by_map_path,
            dgx=dgx,
            citation_direction=citation_direction,
            paper_ids=paper_ids,
            max_concurrent_connections=max_concurrent_connections,
            max_research_plans=max_research_plans,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "network": asdict(self.network),
            "analysis": asdict(self.analysis),
            "prompts": asdict(self.prompts),
            "visualization": asdict(self.visualization),
            "export": {
                "root": str(self.export.output_root),
            },
            "dataset_path": str(self.dataset_path),
            "prompt_templates_dir": str(self.prompt_templates_dir),
        }
        return out


def resolve_config_path(cli_path: Optional[str]) -> Optional[Path]:
    if cli_path:
        return Path(cli_path)
    env_path = os.getenv("SENSEMAK" \
    "G_CONFIG")
    return Path(env_path) if env_path else None


def _resolve_path(value: Optional[str], default: Path, base: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    if not path.is_absolute():
        return (base / path).resolve()
    return path
