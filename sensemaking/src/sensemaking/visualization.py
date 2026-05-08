from __future__ import annotations

from pathlib import Path
from typing import Dict

import networkx as nx
import plotly.graph_objects as go


class NetworkVisualizer:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def render_force_graph(self, graph: nx.DiGraph, communities: Dict[str, int]) -> Dict[str, Path]:
        if graph.number_of_nodes() == 0:
            return {}

        layout = nx.spring_layout(graph, seed=42, k=None)
        node_x = []
        node_y = []
        titles = []
        colors = []
        sizes = []

        for node, (x, y) in layout.items():
            node_x.append(x)
            node_y.append(y)
            titles.append(graph.nodes[node].get("title", node))
            colors.append(communities.get(node, 0))
            citation_count = graph.nodes[node].get("citation_count") or 0
            sizes.append(10 + citation_count ** 0.5)

        edge_x = []
        edge_y = []
        for source, target in graph.edges():
            edge_x += [layout[source][0], layout[target][0], None]
            edge_y += [layout[source][1], layout[target][1], None]

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=0.5, color="#888"),
            hoverinfo="none",
            mode="lines",
        )

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            hoverinfo="text",
            marker=dict(
                showscale=True,
                colorscale="Viridis",
                reversescale=True,
                color=colors,
                size=sizes,
                colorbar=dict(
                    thickness=15,
                    xanchor="left",
                    title=dict(text="Community"),
                ),
                line_width=0,
            ),
            text=titles,
        )

        fig = go.Figure(data=[edge_trace, node_trace], layout=self._default_layout("Citation Network"))

        html_path = self.output_dir / "network.html"
        png_path = self.output_dir / "network.png"
        fig.write_html(str(html_path))
        try:
            fig.write_image(str(png_path))
        except ValueError:
            png_path = None  # type: ignore

        return {"html": html_path, "png": png_path}  # type: ignore

    def _default_layout(self, title: str) -> go.Layout:
        return go.Layout(
            title=dict(text=title, font=dict(size=16)),
            showlegend=False,
            hovermode="closest",
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )
