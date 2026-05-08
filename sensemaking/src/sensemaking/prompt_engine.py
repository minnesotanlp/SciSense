from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
import time

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from .models import CitationNetwork, Paper

if TYPE_CHECKING:
    from .async_llm_client import AsyncLLMClient


ROLE_CATEGORY_MAP = {
    "foundational": "theoretical",
    "bridge": "review",
    "frontier": "empirical",
    "method": "method",
    "supporting": "empirical",
}

CATEGORY_PROMPTS = {
    "theoretical": ["epistemic_choices", "problem_construction", "optimization_landscape", "assumption_architecture"],
    "empirical": ["research_decision_tree", "alternative_universes", "claims_vs_evidence", "method_of_methods"],
    "method": ["intellectual_synthesis", "novelty_attribution", "future_path_dependencies", "method_of_methods"],
    "review": ["problem_construction", "optimization_landscape", "negative_space_analysis", "epistemic_choices"],
}

CATEGORY_ALTERNATIVE_FIELD = {
    "theoretical": "systems theory",
    "empirical": "critical ethnography",
    "method": "human factors engineering",
    "review": "science and technology studies",
}

CATEGORY_ALTERNATIVE_PARADIGM = {
    "theoretical": "constructivist epistemology",
    "empirical": "phenomenology",
    "method": "sociotechnical design",
    "review": "critical rationalism",
}

CATEGORY_DIFFERENT_VENUE = {
    "theoretical": "Journal of Theoretical Computer Science",
    "empirical": "ACL Main Conference",
    "method": "NeurIPS Systems Workshop",
    "review": "Annual Review of Artificial Intelligence",
}

CLUSTER_META_KEYS = ["cluster_meta_analysis", "cluster_future_paths"]

NETWORK_META_KEY = "network_meta_synthesis"


class PromptEngine:
    def __init__(self, templates_dir: Path, model: str, port: int, temperature: float, max_tokens: int, enabled: bool = True) -> None:
        self.templates_dir = templates_dir
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.templates = self._load_templates()
        base_url = f"http://localhost:{port}/v1"
        self.client: Optional[OpenAI] = OpenAI(base_url=base_url, api_key="")

    def _load_templates(self) -> Dict[str, Dict]:
        prompts: Dict[str, Dict] = {}
        for path in self.templates_dir.glob("*.yaml"):
            with path.open("r", encoding="utf-8") as handle:
                prompts[path.stem] = yaml.safe_load(handle) or {}
        return prompts

    def generate_paper_summary(self, paper: Paper, context: Dict) -> Dict[str, str]:
        prompt = self._render_prompt(
            "analysis_prompts",
            "paper_analysis",
            context.get("role", "supporting"),
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "citation_count": paper.citation_count or 0,
                "citing_papers": ", ".join(sorted(paper.backward_citations)) or "None recorded.",
            },
        )
        return self._invoke(prompt, "paper_summary")

    def generate_contributions(self, paper: Paper, context: Dict) -> Dict[str, str]:
        prompt = self._render_prompt(
            "analysis_prompts",
            "paper_contributions",
            context.get("role", "supporting"),
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "backbone_papers": ", ".join(sorted(paper.forward_citations)) or "None listed.",
                "building_papers": ", ".join(sorted(paper.backward_citations)) or "None listed.",
            },
        )
        return self._invoke(prompt, "paper_contributions")

    def generate_research_gaps(self, paper: Paper, context: Dict) -> Dict[str, str]:
        prompt = self._render_prompt(
            "analysis_prompts",
            "paper_gaps",
            context.get("role", "supporting"),
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "known_assumptions": context.get("assumptions", "Assumptions not derived."),
            },
        )
        return self._invoke(prompt, "paper_gaps")

    def analyze_cluster(self, cluster_id: int, papers: List[Paper], network: CitationNetwork) -> Dict[str, str]:
        template_payload = {
            "cluster_id": cluster_id,
            "paper_titles": ", ".join(filter(None, (paper.title for paper in papers))),
            "representative_papers": ", ".join(paper.paper_id for paper in papers[:5]),
            "timeline": self._build_timeline(papers),
        }
        prompt = self._render_prompt("analysis_prompts", "network_insights", "cluster_profile", template_payload)
        return self._invoke(prompt, f"cluster_{cluster_id}")

    def identify_research_gaps(self, cluster_id: int, papers: List[Paper]) -> Dict[str, str]:
        payload = {
            "cluster_id": cluster_id,
            "paper_titles": ", ".join(filter(None, (paper.title for paper in papers))),
        }
        prompt = self._render_prompt("analysis_prompts", "network_insights", "gap_analysis", payload)
        return self._invoke(prompt, f"gaps_{cluster_id}")

    def generate_novel_connections(self, network: CitationNetwork) -> Dict[str, str]:
        payload = {
            "major_clusters": json.dumps(self._clusters_by_role(network)),
            "temporal_flow": json.dumps(self._temporal_profile(network)),
        }
        prompt = self._render_prompt("insight_prompts", "cross_pollination", "novel_connections", payload)
        return self._invoke(prompt, "novel_connections")

    def generate_meta_insights(
        self,
        paper: Paper,
        role: str,
        network: CitationNetwork,
        summary_text: Optional[str] = None,
        contributions_text: Optional[str] = None,
        gaps_text: Optional[str] = None,
    ) -> Dict[str, Dict[str, str]]:
        category = ROLE_CATEGORY_MAP.get(role, "empirical")
        prompt_keys = CATEGORY_PROMPTS.get(category, [])
        if not prompt_keys:
            return {}

        context = self._build_meta_context(
            paper,
            category,
            network,
            summary_text=summary_text,
            contributions_text=contributions_text,
            gaps_text=gaps_text,
        )
        results: Dict[str, Dict[str, str]] = {}
        for key in prompt_keys:
            prompt = self._render_prompt("meta_prompts", "paper_level", key, context)
            enriched_prompt = self._prepend_paper_context(
                paper,
                category,
                summary_text,
                contributions_text,
                gaps_text,
                prompt,
            )
            results[key] = self._invoke(enriched_prompt, f"meta_{key}_{paper.paper_id}")
        return results

    def generate_cluster_meta_insights(self, cluster_id: int, papers: List[Paper], network: CitationNetwork) -> Dict[str, Dict[str, str]]:
        if not papers:
            return {}

        context = self._build_cluster_meta_context(cluster_id, papers, network)
        outputs: Dict[str, Dict[str, str]] = {}
        for key in CLUSTER_META_KEYS:
            prompt = self._render_prompt("meta_prompts", "cluster_level", key, context)
            enriched_prompt = self._prepend_cluster_context(cluster_id, papers, network, context, prompt)
            outputs[key] = self._invoke(enriched_prompt, f"cluster_meta_{key}_{cluster_id}")
        return outputs

    def generate_network_meta_insights(self, network: CitationNetwork) -> Dict[str, Dict[str, str]]:
        context = self._build_network_meta_context(network)
        prompt = self._render_prompt("meta_prompts", "network_level", NETWORK_META_KEY, context)
        enriched_prompt = self._prepend_network_context(network, context, prompt)
        return {NETWORK_META_KEY: self._invoke(enriched_prompt, "network_meta")}

    def _invoke(self, prompt: str, label: str) -> Dict[str, str]:
        if not self.client:
            return {"label": label, "prompt": prompt, "response": "LLM disabled."}

        text = None
        timer_exponential = 1
        while text is None:
            try:
                response = self.client.completions.create(
                    model=self.model,
                    prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                text = response.choices[0].text.strip()
            except Exception as e:
                time.sleep(timer_exponential)
                timer_exponential *=2
                
            
        return {"label": label, "prompt": prompt, "response": text}

    def _render_prompt(self, template_group: str, category: str, key: str, values: Dict[str, str]) -> str:
        group = self.templates.get(template_group, {})
        template_entry = group.get(category, {}).get(key)
        if not template_entry:
            return json.dumps(values)
        if isinstance(template_entry, dict):
            template = template_entry.get("template")
            if not template:
                return json.dumps(values)
        else:
            template = template_entry
        return template.format(**values)
    
    def generate_streamlined_summary(self, paper: Paper, context: Dict) -> Dict[str, str]:
        prompt = self._render_prompt(
            "streamlined_prompts",
            "paper_summary",
            "five_paragraph",
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "role": context.get("role", "supporting"),
                "builds_on": ", ".join(sorted(paper.forward_citations)) or "None listed.",
                "extended_by": ", ".join(sorted(paper.backward_citations)) or "None listed.",
            },
        )
        return self._invoke(prompt, "streamlined_summary")
    
    def _build_meta_context(
        self,
        paper: Paper,
        category: str,
        network: CitationNetwork,
        summary_text: Optional[str] = None,
        contributions_text: Optional[str] = None,
        gaps_text: Optional[str] = None,
    ) -> Dict[str, str]:
        forward = sorted(paper.forward_citations)
        backward = sorted(paper.backward_citations)
        combined: List[str] = []
        for pid in forward + backward:
            if pid not in combined:
                combined.append(pid)

        context = {
            "paper_id": paper.paper_id,
            "paper_title": paper.title or paper.paper_id,
            "paper_year": str(paper.year or "Unknown"),
            "paper_role": category,
            "paper_abstract": self._clip_text(paper.abstract),
            "paper_summary": self._clip_text(summary_text),
            "paper_contributions": self._clip_text(contributions_text),
            "paper_gaps": self._clip_text(gaps_text),
            "work_ids": self._format_reference_list(combined, network),
            "cited_ids": self._format_reference_list(forward, network),
            "alternative_field": CATEGORY_ALTERNATIVE_FIELD.get(category, "systems thinking"),
            "path_dependencies": self._format_reference_list(backward, network),
            "work_id_1": self._select_reference_from_list(combined, network, 0),
            "work_id_2": self._select_reference_from_list(combined, network, 1),
            "alternative_prior_work": self._select_reference_from_list(backward, network, 0),
            "actual_cited_work": self._select_reference_from_list(forward, network, 0),
            "different_venue": CATEGORY_DIFFERENT_VENUE.get(category, "Interdisciplinary Journal"),
            "prior_work": self._format_reference_list(forward, network),
            "cited_works": self._format_reference_list(forward, network),
            "alternative_paradigm": CATEGORY_ALTERNATIVE_PARADIGM.get(category, "pragmatism"),
            "work_1": self._select_reference_from_list(combined, network, 0),
            "work_2": self._select_reference_from_list(combined, network, 1),
            "older_work": self._select_reference_from_list(combined, network, 2),
        }
        return {key: value or "None identified" for key, value in context.items()}

    def _build_cluster_meta_context(self, cluster_id: int, papers: List[Paper], network: CitationNetwork) -> Dict[str, str]:
        paper_ids = [paper.paper_id for paper in papers]
        cluster_papers = ", ".join(self._paper_signature(pid, network) for pid in paper_ids)

        aggregated_citations: List[str] = []
        for paper in papers:
            for cite in sorted(paper.forward_citations):
                if cite not in aggregated_citations:
                    aggregated_citations.append(cite)

        pagerank = network.metrics.get("pagerank", {}) if network.metrics else {}
        seed_sorted = sorted(paper_ids, key=lambda pid: pagerank.get(pid, 0.0), reverse=True)
        seed_papers = ", ".join(self._paper_signature(pid, network) for pid in seed_sorted[:5])

        role_counts: Dict[str, int] = {}
        for paper in papers:
            role = network.roles.get(paper.paper_id, "supporting")
            role_counts[role] = role_counts.get(role, 0) + 1

        return {
            "cluster_id": str(cluster_id),
            "cluster_papers": cluster_papers or "None",
            "cluster_citations": self._format_reference_list(aggregated_citations, network),
            "seed_papers": seed_papers or cluster_papers or "None",
            "cluster_size": str(len(papers)),
            "cluster_roles": json.dumps(role_counts, indent=2),
        }

    def _build_network_meta_context(self, network: CitationNetwork) -> Dict[str, str]:
        community_roles: Dict[str, Dict[str, int]] = {}
        for paper_id, community_id in network.communities.items():
            role = network.roles.get(paper_id, "supporting")
            role_counts = community_roles.setdefault(str(community_id), {})
            role_counts[role] = role_counts.get(role, 0) + 1
        return {
            "community_roles": json.dumps(community_roles, indent=2),
            "network_nodes": str(len(network.papers)),
            "network_edges": str(len(network.directed_edges)),
        }

    def _format_reference_list(self, ids: List[str], network: CitationNetwork, limit: int = 8) -> str:
        if not ids:
            return "None"
        snippets = [self._paper_signature(pid, network) for pid in ids[:limit]]
        remainder = len(ids) - limit
        if remainder > 0:
            snippets.append(f"+{remainder} more")
        return ", ".join(snippets)

    def _select_reference_from_list(self, ids: List[str], network: CitationNetwork, index: int) -> str:
        if index >= len(ids):
            return "None"
        return self._paper_signature(ids[index], network)

    def _paper_signature(self, paper_id: str, network: CitationNetwork) -> str:
        ref = network.papers.get(paper_id)
        if ref and ref.title:
            return f"{paper_id}::{ref.title}"
        return paper_id

    def _clip_text(self, text: Optional[str], limit: int = 1200) -> str:
        if not text:
            return "Not provided"
        text = text.strip()
        if len(text) <= limit:
            return text
        return text[: limit - 3] + "..."

    def _prepend_paper_context(
        self,
        paper: Paper,
        category: str,
        summary_text: Optional[str],
        contributions_text: Optional[str],
        gaps_text: Optional[str],
        prompt_body: str,
    ) -> str:
        header = [
            f"Paper ID: {paper.paper_id}",
            f"Title: {paper.title or 'Untitled'}",
            f"Role Category: {category}",
            f"Year: {paper.year or 'Unknown'}",
            "Abstract: " + self._clip_text(paper.abstract, limit=1200),
        ]
        if summary_text:
            header.append("Prior Summary: " + self._clip_text(summary_text, limit=1200))
        if contributions_text:
            header.append("Known Contributions: " + self._clip_text(contributions_text, limit=1200))
        if gaps_text:
            header.append("Known Gaps: " + self._clip_text(gaps_text, limit=1200))
        header.append("-- Meta-Level Analysis Prompt --")
        return "\n".join(header) + "\n\n" + prompt_body

    def _prepend_cluster_context(
        self,
        cluster_id: int,
        papers: List[Paper],
        network: CitationNetwork,
        context: Dict[str, str],
        prompt_body: str,
    ) -> str:
        header = [
            f"Cluster ID: {cluster_id}",
            f"Cluster Size: {len(papers)}",
            "Role Distribution: " + context.get("cluster_roles", "{}"),
            "Representative Papers: " + context.get("seed_papers", "None"),
            "All Papers: " + context.get("cluster_papers", "None"),
            "Shared Citations: " + context.get("cluster_citations", "None"),
            "-- Cluster Meta-Level Prompt --",
        ]
        return "\n".join(header) + "\n\n" + prompt_body

    def _prepend_network_context(
        self,
        network: CitationNetwork,
        context: Dict[str, str],
        prompt_body: str,
    ) -> str:
        header = [
            f"Network Nodes: {context.get('network_nodes', len(network.papers))}",
            f"Network Edges: {context.get('network_edges', len(network.directed_edges))}",
            "Community Roles: " + context.get("community_roles", "{}"),
            "-- Network Meta-Level Prompt --",
        ]
        return "\n".join(header) + "\n\n" + prompt_body

    @staticmethod
    def _build_timeline(papers: List[Paper]) -> str:
        pairs = sorted(((paper.year or 0, paper.title or paper.paper_id) for paper in papers), key=lambda x: x[0])
        return " | ".join(f"{year}:{title}" for year, title in pairs if year)

    @staticmethod
    def _clusters_by_role(network: CitationNetwork) -> Dict[str, List[str]]:
        clusters: Dict[str, List[str]] = {}
        for paper_id, role in network.roles.items():
            clusters.setdefault(role, []).append(paper_id)
        return clusters

    @staticmethod
    def _temporal_profile(network: CitationNetwork) -> Dict[str, int]:
        profile: Dict[str, int] = {}
        for paper in network.papers.values():
            if paper.year:
                profile[str(paper.year)] = profile.get(str(paper.year), 0) + 1
        return profile
    def _should_retry_without_temperature(self, error: Exception) -> bool:
        message = str(error).lower()
        if "unsupported parameter" in message and "temperature" in message:
            return True
        if "param" in message and "temperature" in message and "invalid" in message:
            return True
        return False

    # -------------------------------------------------------------------------
    # Async methods for high-concurrency pipeline execution
    # -------------------------------------------------------------------------

    async def generate_paper_summary_async(
        self, paper: Paper, context: Dict, client: "AsyncLLMClient"
    ) -> Dict[str, str]:
        """Async version of generate_paper_summary using shared AsyncLLMClient."""
        prompt = self._render_prompt(
            "analysis_prompts",
            "paper_analysis",
            context.get("role", "supporting"),
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "citation_count": paper.citation_count or 0,
                "citing_papers": ", ".join(sorted(paper.backward_citations)) or "None recorded.",
            },
        )
        return await self._invoke_async(prompt, "paper_summary", client)

    async def generate_contributions_async(
        self, paper: Paper, context: Dict, client: "AsyncLLMClient"
    ) -> Dict[str, str]:
        """Async version of generate_contributions using shared AsyncLLMClient."""
        prompt = self._render_prompt(
            "analysis_prompts",
            "paper_contributions",
            context.get("role", "supporting"),
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "backbone_papers": ", ".join(sorted(paper.forward_citations)) or "None listed.",
                "building_papers": ", ".join(sorted(paper.backward_citations)) or "None listed.",
            },
        )
        return await self._invoke_async(prompt, "paper_contributions", client)

    async def generate_research_gaps_async(
        self, paper: Paper, context: Dict, client: "AsyncLLMClient"
    ) -> Dict[str, str]:
        """Async version of generate_research_gaps using shared AsyncLLMClient."""
        prompt = self._render_prompt(
            "analysis_prompts",
            "paper_gaps",
            context.get("role", "supporting"),
            {
                "title": paper.title or paper.paper_id,
                "abstract": paper.abstract or "Abstract unavailable.",
                "known_assumptions": context.get("assumptions", "Assumptions not derived."),
            },
        )
        return await self._invoke_async(prompt, "paper_gaps", client)

    async def _invoke_async(
        self, prompt: str, label: str, client: "AsyncLLMClient"
    ) -> Dict[str, str]:
        """Async invocation using the shared AsyncLLMClient."""
        response = await client.complete(
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return {"label": label, "prompt": prompt, "response": response.text}
