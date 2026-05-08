from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable

import networkx as nx
import numpy as np
from networkx.algorithms.community import greedy_modularity_communities

from .models import CitationNetwork

try:
    from community import best_partition  # type: ignore
except ImportError:  # pragma: no cover
    best_partition = None  # type: ignore


class CitationNetworkAnalyzer:
    def __init__(self, graph: nx.DiGraph) -> None:
        self.graph = graph

    def compute_metrics(self) -> Dict[str, Dict[str, float]]:
        metrics: Dict[str, Dict[str, float]] = {}

        if self.graph.number_of_nodes() == 0:
            return metrics

        betweenness = nx.betweenness_centrality(self.graph)
        pagerank: Dict[str, float] = {}
        if self.graph.number_of_edges():
            try:
                pagerank = nx.pagerank(self.graph, alpha=0.85)
            except ModuleNotFoundError:
                pagerank = _dense_pagerank(self.graph, alpha=0.85)

        metrics["betweenness"] = betweenness
        metrics["pagerank"] = pagerank
        return metrics

    def detect_communities(self) -> Dict[str, int]:
        if self.graph.number_of_nodes() == 0:
            return {}

        undirected = self.graph.to_undirected()

        if best_partition:
            partition = best_partition(undirected)
            return {str(node): int(community) for node, community in partition.items()}

        communities = greedy_modularity_communities(undirected)
        result: Dict[str, int] = {}
        for community_id, members in enumerate(communities):
            for node in members:
                result[str(node)] = community_id
        return result

    def assign_roles(self, metrics: Dict[str, Dict[str, float]]) -> Dict[str, str]:
        betweenness = metrics.get("betweenness", {})
        pagerank = metrics.get("pagerank", {})

        sorted_by_pagerank = sorted(pagerank.items(), key=lambda kv: kv[1], reverse=True)
        sorted_by_betweenness = sorted(betweenness.items(), key=lambda kv: kv[1], reverse=True)

        top_pagerank = {node for node, _ in sorted_by_pagerank[: max(1, len(sorted_by_pagerank) // 5)]}
        top_betweenness = {node for node, _ in sorted_by_betweenness[: max(1, len(sorted_by_betweenness) // 5)]}

        roles: Dict[str, str] = {}
        for node in self.graph.nodes:
            year = self.graph.nodes[node].get("year")
            citation_count = self.graph.nodes[node].get("citation_count", 0) or 0
            out_degree = self.graph.out_degree(node)
            in_degree = self.graph.in_degree(node)

            if node in top_pagerank and citation_count > 10:
                roles[node] = "foundational"
            elif node in top_betweenness:
                roles[node] = "bridge"
            elif year and year >= self._recent_threshold():
                roles[node] = "frontier"
            elif out_degree >= 3 and in_degree >= 3:
                roles[node] = "method"
            else:
                roles[node] = "supporting"

        return roles

    def _recent_threshold(self) -> int:
        years = [self.graph.nodes[node].get("year") for node in self.graph.nodes if self.graph.nodes[node].get("year")]
        if not years:
            return 9999
        years.sort(reverse=True)
        top_quantile_index = max(0, len(years) // 4 - 1)
        return years[top_quantile_index]


def enrich_network(network: CitationNetwork, analyzer: CitationNetworkAnalyzer) -> None:
    metrics = analyzer.compute_metrics()
    communities = analyzer.detect_communities()
    roles = analyzer.assign_roles(metrics)

    network.metrics = metrics
    network.communities = communities
    network.roles = roles


def _dense_pagerank(graph: nx.DiGraph, alpha: float = 0.85, max_iter: int = 100, tol: float = 1.0e-6) -> Dict[str, float]:
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    index = {node: idx for idx, node in enumerate(nodes)}
    matrix = np.zeros((n, n), dtype=float)
    for source in nodes:
        col = index[source]
        successors = list(graph.successors(source))
        if successors:
            weight = 1.0 / len(successors)
            for target in successors:
                matrix[index[target], col] += weight
        else:
            matrix[:, col] += 1.0 / n

    rank = np.full(n, 1.0 / n, dtype=float)
    teleport = np.full(n, 1.0 / n, dtype=float)

    for _ in range(max_iter):
        prev = rank.copy()
        rank = alpha * matrix @ rank + (1 - alpha) * teleport
        if np.linalg.norm(rank - prev, 1) < tol:
            break

    rank_sum = rank.sum()
    if rank_sum > 0:
        rank /= rank_sum

    return {nodes[i]: float(rank[i]) for i in range(n)}
