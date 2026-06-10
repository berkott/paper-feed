"""Weekly citation snapshots + velocity calculation for the resurface pool."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from paper_feed import state as st
from paper_feed.semantic_scholar import SemanticScholarClient

CITATION_HISTORY_WEEKS = 13


def iso_week(dt: datetime | None = None) -> str:
    dt = dt or datetime.now(timezone.utc)
    y, w, _ = dt.isocalendar()
    return f"{y}-W{w:02d}"


async def snapshot(
    ss: SemanticScholarClient,
    arxiv_ids: list[str],
    state: st.State,
    week: str | None = None,
) -> dict[str, dict]:
    """Fetch fresh citation counts + reference lists for `arxiv_ids`.

    Updates state.citations in place. Returns {arxiv_id: ss_paper_dict}.
    """
    week = week or iso_week()
    if not arxiv_ids:
        return {}
    ss_ids = [f"arxiv:{a}" for a in arxiv_ids]
    fields = "title,citationCount,externalIds,references.externalIds"
    rows = await ss.batch_papers(ss_ids, fields=fields)

    out: dict[str, dict] = {}
    for arxiv_id, row in zip(arxiv_ids, rows):
        if not row:
            continue
        out[arxiv_id] = row
        count = int(row.get("citationCount") or 0)
        history = state.citations.get(arxiv_id, [])
        if history and history[-1][0] == week:
            history[-1] = (week, count)
        else:
            history.append((week, count))
        state.citations[arxiv_id] = history[-CITATION_HISTORY_WEEKS:]
    return out


def velocity(arxiv_id: str, state: st.State, published: datetime) -> tuple[float, int]:
    """Return (velocity_score, citation_delta_this_week)."""
    hist = state.citations.get(arxiv_id, [])
    if len(hist) < 2:
        return 0.0, 0
    last_count = hist[-1][1]
    prev_count = hist[-2][1]
    delta = last_count - prev_count
    age_days = (datetime.now(timezone.utc) - published).days
    age_weeks = max(age_days / 7.0, 1.0)
    return delta / math.sqrt(age_weeks), delta


def references_arxiv_ids(ss_paper: dict) -> set[str]:
    """Extract arxiv_ids of papers cited by `ss_paper`."""
    refs = ss_paper.get("references") or []
    out: set[str] = set()
    for r in refs:
        ext = (r or {}).get("externalIds") or {}
        if (aid := ext.get("ArXiv")) is not None:
            out.add(aid)
    return out
