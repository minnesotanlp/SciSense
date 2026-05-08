from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass(slots=True)
class Paper:
    paper_id: str
    title: Optional[str]
    abstract: Optional[str]
    authors: List[str]
    text: Optional[str]
    year: Optional[int]
    venue: Optional[str]
    citation_count: Optional[int]
    forward_citations: Set[str] = field(default_factory=set)
    backward_citations: Set[str] = field(default_factory=set)

    def all_neighbors(self) -> Set[str]:
        return self.forward_citations | self.backward_citations


@dataclass
class CitationNetwork:
    papers: Dict[str, Paper]
    directed_edges: Set[tuple[str, str]]
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    communities: Dict[str, int] = field(default_factory=dict)
    roles: Dict[str, str] = field(default_factory=dict)
