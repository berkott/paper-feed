from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Paper(BaseModel):
    id: str
    title: str
    authors: list[str]
    abstract: str
    published: datetime
    url: str
    sources: list[str] = Field(default_factory=list)
    arxiv_id: str | None = None
    semantic_scholar_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Scores(BaseModel):
    relevance: int
    novelty: int
    importance: int
    why_short: str | None = None

    @property
    def max(self) -> int:
        return max(self.relevance, self.novelty, self.importance)


class ScoredPaper(BaseModel):
    paper: Paper
    scores: Scores


class ChosenPaper(BaseModel):
    paper: Paper
    scores: Scores
    theme: str
    why_chosen: str
    tldr: str | None = None


class IncludedItem(BaseModel):
    """Auto-included via always_include_authors — bypasses scoring/selection."""
    paper: Paper
    matched_author: str
    tldr: str | None = None


class ResurfacedPaper(BaseModel):
    paper: Paper
    citation_delta: int
    citations_now: int
    velocity: float
    co_citation_count: int
    co_cited_by: list[str] = Field(default_factory=list)
    why_now: str
