from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Set, Tuple

import networkx as nx

from .models import CitationNetwork, Paper


@dataclass(slots=True)
class TraversalParams:
    max_depth: int
    max_papers_per_level: int
    min_citation_count: int
    include_forward: bool = True
    include_backward: bool = True


class CitationNetworkBuilder:
    def __init__(self, papers: Dict[str, Paper], params: TraversalParams) -> None:
        self.papers = papers
        self.params = params

    def build(self, start_paper_id: str) -> CitationNetwork:
        visited: Set[str] = set()
        queue: deque[Tuple[str, int]] = deque([(start_paper_id, 0)])
        edges: Set[Tuple[str, str]] = set()

        while queue:
            paper_id, level = queue.popleft()
            if paper_id in visited:
                continue
            visited.add(paper_id)

            paper = self.papers.get(paper_id)
            if not paper:
                continue

            neighbors = self._select_neighbors(paper)
            for neighbor_id in neighbors:
                edges.add((paper_id, neighbor_id))
                if level + 1 <= self.params.max_depth:
                    queue.append((neighbor_id, level + 1))

        filtered_edges: Set[Tuple[str, str]] = set()
        edge_nodes: Set[str] = set()
        for source, target in edges:
            if source in self.papers and target in self.papers:
                filtered_edges.add((source, target))
                edge_nodes.add(source)
                edge_nodes.add(target)

        all_nodes = visited | edge_nodes
        subgraph_papers = {pid: self.papers[pid] for pid in all_nodes if pid in self.papers}
        return CitationNetwork(papers=subgraph_papers, directed_edges=filtered_edges)

    def _select_neighbors(self, paper: Paper) -> Iterable[str]:
        neighbors: Set[str] = set()
        if self.params.include_forward:
            neighbors.update(paper.forward_citations)
        if self.params.include_backward:
            neighbors.update(paper.backward_citations)
        neighbors = list(neighbors)
        if not neighbors:
            return []

        neighbors = [pid for pid in neighbors if pid in self.papers]

        if self.params.min_citation_count > 0:
            neighbors = [
                pid
                for pid in neighbors
                if (self.papers.get(pid) and (self.papers[pid].citation_count or 0) >= self.params.min_citation_count)
            ]

        neighbors.sort(key=self._neighbor_sort_key, reverse=True)
        return neighbors[: self.params.max_papers_per_level]

    def to_networkx(self, network: CitationNetwork) -> nx.DiGraph:
        graph = nx.DiGraph()
        for paper_id, paper in network.papers.items():
            graph.add_node(
                paper_id,
                title=paper.title,
                year=paper.year,
                citation_count=paper.citation_count,
            )
        graph.add_edges_from(network.directed_edges)
        return graph

    def _neighbor_sort_key(self, neighbor_id: str) -> tuple[int, int]:
        paper = self.papers.get(neighbor_id)
        if not paper:
            return (0, 0)
        citation_count = paper.citation_count or 0
        year = paper.year or 0
        return citation_count, year
