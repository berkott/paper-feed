from __future__ import annotations

import re

from rapidfuzz import fuzz

from paper_feed.models import Paper

_ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,6})(?:v\d+)?\b")
_NORM_RE = re.compile(r"[^a-z0-9]+")
FUZZY_THRESHOLD = 92


def extract_arxiv_id(url: str | None) -> str | None:
    if not url:
        return None
    m = _ARXIV_RE.search(url)
    return m.group(1) if m else None


def _norm_title(t: str) -> str:
    return _NORM_RE.sub(" ", t.lower()).strip()


def _merge(into: Paper, other: Paper) -> None:
    for s in other.sources:
        if s not in into.sources:
            into.sources.append(s)
    if not into.arxiv_id and other.arxiv_id:
        into.arxiv_id = other.arxiv_id
    if not into.semantic_scholar_id and other.semantic_scholar_id:
        into.semantic_scholar_id = other.semantic_scholar_id
    # Source-specific keys are namespaced (arxiv_*, hf_*, openreview_*) so dict.update is safe.
    into.extra.update(other.extra)
    if other.published < into.published:
        into.published = other.published
    if len(other.abstract) > len(into.abstract):
        into.abstract = other.abstract


def dedup(papers: list[Paper]) -> list[Paper]:
    by_arxiv: dict[str, Paper] = {}
    no_arxiv: list[Paper] = []

    for p in papers:
        aid = p.arxiv_id or extract_arxiv_id(p.url)
        if aid:
            p.arxiv_id = aid
            p.id = f"arxiv:{aid}"
            if aid in by_arxiv:
                _merge(by_arxiv[aid], p)
            else:
                by_arxiv[aid] = p
        else:
            no_arxiv.append(p)

    seen_titles: dict[str, Paper] = {_norm_title(p.title): p for p in by_arxiv.values()}
    leftover: list[Paper] = []

    for p in no_arxiv:
        nt = _norm_title(p.title)
        if nt in seen_titles:
            _merge(seen_titles[nt], p)
            continue
        best, best_score = None, 0
        for existing_nt, existing in seen_titles.items():
            score = fuzz.ratio(nt, existing_nt)
            if score > best_score:
                best, best_score = existing, score
        if best is not None and best_score >= FUZZY_THRESHOLD:
            _merge(best, p)
        else:
            seen_titles[nt] = p
            leftover.append(p)

    return list(by_arxiv.values()) + leftover
