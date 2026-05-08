from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional, Set

from .models import Paper


INLINE_CITATION_PATTERN = re.compile(r"\[\{(\d+)\}\]")


class DataLoader:
    def __init__(self, dataset_path: Path) -> None:
        self.dataset_path = dataset_path

    def load_dataset(self) -> Dict[str, Paper]:
        with self.dataset_path.open("r", encoding="utf-8") as handle:
            raw: Dict[str, dict] = json.load(handle)

        papers: Dict[str, Paper] = {}
        for paper_id, payload in raw.items():
            forward_citations = self._extract_structured_citations(payload.get("cites"))
            forward_citations |= self._extract_inline_citations(payload)

            paper = Paper(
                paper_id=paper_id,
                title=self._strip_brackets(payload.get("title")),
                abstract=payload.get("abstract"),
                authors=self._parse_authors(payload.get("authors")),
                text=payload.get("text"),
                year=self._parse_year(payload),
                venue=None,
                citation_count=payload.get("citation_count"),
                forward_citations=forward_citations,
            )
            papers[paper_id] = paper

        self._populate_backward_links(papers)
        return papers

    @staticmethod
    def _extract_structured_citations(raw_cites: Optional[str]) -> Set[str]:
        if not raw_cites:
            return set()
        try:
            parsed = json.loads(raw_cites)
        except json.JSONDecodeError:
            return set()

        citations: Set[str] = set()
        for entry in parsed:
            citees = entry.get("citee") if isinstance(entry, dict) else None
            if not citees:
                continue
            for citee in citees:
                if citee is None:
                    continue
                citations.add(str(citee))
        return citations

    @staticmethod
    def _extract_inline_citations(payload: dict) -> Set[str]:
        texts: list[str] = []
        for key in ("text", "abstract", "introduction", "related_work"):
            value = payload.get(key)
            if value:
                texts.append(value)

        citations: Set[str] = set()
        for text in texts:
            citations |= set(match.group(1) for match in INLINE_CITATION_PATTERN.finditer(text))
        return citations

    @staticmethod
    def _strip_brackets(title: Optional[str]) -> Optional[str]:
        if not title:
            return title
        if title.startswith("[") and title.endswith("]"):
            try:
                unpacked = json.loads(title)
                if isinstance(unpacked, list):
                    return unpacked[0]
            except json.JSONDecodeError:
                return title.strip("[]")
        return title

    @staticmethod
    def _parse_authors(raw_authors: Optional[str]) -> list[str]:
        if not raw_authors:
            return []
        try:
            parsed = json.loads(raw_authors)
        except json.JSONDecodeError:
            return []
        authors = []
        for entry in parsed:
            name = entry.get("name")
            if name:
                authors.append(name)
        return authors

    @staticmethod
    def _parse_year(payload: dict) -> Optional[int]:
        year = payload.get("year")
        if isinstance(year, int):
            return year
        return None

    @staticmethod
    def _populate_backward_links(papers: Dict[str, Paper]) -> None:
        for paper in papers.values():
            for citee_id in paper.forward_citations:
                neighbor = papers.get(citee_id)
                if neighbor:
                    neighbor.backward_citations.add(paper.paper_id)
