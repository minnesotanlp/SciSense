from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import networkx as nx

from .models import CitationNetwork, Paper


class Exporter:
    def __init__(self, network_output: Path, obsidian_output: Path, 
                 obsidian_streamlined_output: Optional[Path] = None,) -> None:
        self.network_output = network_output
        self.obsidian_output = obsidian_output
        self.obsidian_streamlined_output = obsidian_streamlined_output

        self.network_output.mkdir(parents=True, exist_ok=True)
        self.obsidian_output.mkdir(parents=True, exist_ok=True)
        if self.obsidian_streamlined_output:
            self.obsidian_streamlined_output.mkdir(parents=True, exist_ok=True)

    def get_paper_location(self, base_path: Path, paper_id: int) -> Path:
        x_string = f"{int(paper_id)//(250*250)}"
        y_string = f"{int(paper_id)//(250)}"
        dir_path = base_path / x_string / y_string
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    def export_network(self, graph: nx.DiGraph, network: CitationNetwork, selected_paper_id: int) -> Dict[str, Path]:
        graph_json_path = self.get_paper_location(self.network_output, selected_paper_id) / f"{selected_paper_id}_citation_network.json"

        serializable = {
            "nodes": [
                {
                    "id": node,
                    "title": data.get("title"),
                    "year": data.get("year"),
                    "citation_count": data.get("citation_count"),
                    "community": network.communities.get(node),
                    "role": network.roles.get(node),
                }
                for node, data in graph.nodes(data=True)
            ],
            "edges": [{"source": u, "target": v} for u, v in graph.edges()],
            "metrics": network.metrics,
        }

        with graph_json_path.open("w", encoding="utf-8") as handle:
            json.dump(serializable, handle, indent=2)

        return {"json": graph_json_path}

    def export_insights(self, insights: Dict, manifest: Optional[Dict] = None) -> Path:
        insights_path = self.insights_output / "insights.json"
        payload = {"insights": insights}
        if manifest:
            payload["manifest"] = manifest
        with insights_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return insights_path

    def export_obsidian_notes(self, papers: Iterable[Paper], network: CitationNetwork, insights: Dict[str, Dict]) -> None:
        for paper in papers:
            file_path = self.get_paper_location(self.obsidian_output, int(paper.paper_id)) / f"{paper.paper_id}.md"
            note = self._build_note(paper, network, insights.get(paper.paper_id, {}))
            with file_path.open("w", encoding="utf-8") as handle:
                handle.write(note)
    
    def export_streamlined_notes(self, papers: Iterable[Paper], insights: Dict[str, Dict]) -> None:
        if not self.obsidian_streamlined_output:
            return
        for paper in papers:
            file_path = self.get_paper_location(self.obsidian_streamlined_output, int(paper.paper_id)) / f"{paper.paper_id}.md"
            note = self._build_streamlined_note(paper, insights.get(paper.paper_id, {}))
            if note is None:
                continue
            with file_path.open("w", encoding="utf-8") as handle:
                handle.write(note)

    def _build_note(self, paper: Paper, network: CitationNetwork, paper_insights: Dict) -> str:
        lines = [
            f"# {paper.title or paper.paper_id}",
            "",
            "## Metadata",
            f"- `ID`: {paper.paper_id}",
            f"- `Authors`: {', '.join(paper.authors) or 'Unknown'}",
            f"- `Year`: {paper.year or 'Unknown'}",
            f"- `Venue`: {paper.venue or 'Unknown'}",
            f"- `Role`: {network.roles.get(paper.paper_id, 'Unassigned')}",
            f"- `Community`: {network.communities.get(paper.paper_id, 'Unassigned')}",
            f"- `Citation Count`: {paper.citation_count or 'Unknown'}",
            "",
        ]

        if paper.abstract:
            lines.extend(["## Abstract", paper.abstract, ""])

        summary = paper_insights.get("summary")
        contributions = paper_insights.get("contributions")
        gaps = paper_insights.get("gaps")

        if summary:
            lines.extend(["## Summary", summary, ""])
        if contributions:
            lines.extend(["## Key Contributions", contributions, ""])
        if gaps:
            lines.extend(["## Research Gaps", gaps, ""])

        meta_insights = paper_insights.get("meta") or {}
        if meta_insights:
            lines.append("## Meta-Level Insights")
            for key, payload in meta_insights.items():
                response = payload.get("response") if isinstance(payload, dict) else None
                if not response:
                    continue
                section_title = key.replace("_", " ").title()
                lines.extend([f"### {section_title}", response, ""])

        if paper.forward_citations:
            lines.append("## Builds Upon")
            for neighbor in sorted(paper.forward_citations):
                lines.append(f"- [[{neighbor}]]")
            lines.append("")

        if paper.backward_citations:
            lines.append("## Extended By")
            for neighbor in sorted(paper.backward_citations):
                lines.append(f"- [[{neighbor}]]")
            lines.append("")

        insights_block = paper_insights.get("novel_insights")
        if insights_block:
            lines.extend(["## Novel Insights", insights_block, ""])

        tags = ["paper"]
        if paper.year:
            tags.append(f"year/{paper.year}")
        role = network.roles.get(paper.paper_id)
        if role:
            tags.append(f"role/{role}")
        lines.append("## Tags")
        lines.append(" ".join(f"#{tag}" for tag in tags))
        lines.append("")
        return "\n".join(lines)


    def _build_streamlined_note(self, paper: Paper, paper_insights: Dict) -> Optional[str]:
        summary = paper_insights.get("streamlined_summary")
        if not summary:
            return None

        lines = [f"# {paper.title or paper.paper_id}", ""]
        paragraphs = [para.strip() for para in summary.split("\n") if para.strip()]
        if paragraphs:
            lines.append("## Streamlined Synopsis")
            lines.append("")
            for paragraph in paragraphs:
                lines.append(paragraph)
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"