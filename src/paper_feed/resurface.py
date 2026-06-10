"""Past-90d pool management + resurface scoring (velocity + co-citation)."""

from __future__ import annotations

from datetime import datetime, timezone

from paper_feed import citations, state as st
from paper_feed.models import ChosenPaper, Paper, ResurfacedPaper, ScoredPaper
from paper_feed.semantic_scholar import SemanticScholarClient

CO_CITATION_WEIGHT = 5.0  # how much one this-week-citation boosts vs raw delta


def update_pool(
    state: st.State,
    scored: list[ScoredPaper],
    chosen_ids: set[str],
    window_days: int,
    relevance_floor: int = 7,
) -> None:
    """Add high-scoring-but-not-chosen papers to pool. Drop expired entries."""
    week = citations.iso_week()
    now = datetime.now(timezone.utc)
    for s in scored:
        if s.paper.id in chosen_ids:
            continue
        if not s.paper.arxiv_id:
            continue  # citation tracking requires arxiv_id (uses SS arxiv: prefix)
        if s.scores.relevance < relevance_floor:
            continue
        if s.paper.id in state.pool:
            continue
        state.pool[s.paper.id] = st.PoolEntry(
            paper=s.paper, first_seen=now, relevance_score=s.scores.relevance
        )

    cutoff = now.timestamp() - window_days * 86400
    expired = [
        pid
        for pid, entry in state.pool.items()
        if entry.paper.published.timestamp() < cutoff
    ]
    for pid in expired:
        del state.pool[pid]


async def compute(
    ss: SemanticScholarClient,
    state: st.State,
    chosen: list[ChosenPaper],
    k: int,
) -> list[ResurfacedPaper]:
    """Snapshot citations for pool + chosen, compute scores, pick top-k."""
    if not state.pool:
        return []

    pool_ids = [e.paper.arxiv_id for e in state.pool.values() if e.paper.arxiv_id]
    chosen_ids = [c.paper.arxiv_id for c in chosen if c.paper.arxiv_id]
    all_ids = list(set(pool_ids + chosen_ids))

    print(
        f"  snapshotting citations for {len(pool_ids)} pool + "
        f"{len(chosen_ids)} chosen papers..."
    )
    ss_data = await citations.snapshot(ss, all_ids, state)

    chosen_refs: dict[str, set[str]] = {}
    for c in chosen:
        if c.paper.arxiv_id and (row := ss_data.get(c.paper.arxiv_id)):
            chosen_refs[c.paper.arxiv_id] = citations.references_arxiv_ids(row)

    scored_pool: list[tuple[float, ResurfacedPaper]] = []
    for entry in state.pool.values():
        aid = entry.paper.arxiv_id
        if not aid or aid not in ss_data:
            continue
        row = ss_data[aid]
        v_score, delta = citations.velocity(aid, state, entry.paper.published)
        co_cited_by = [
            chosen_aid for chosen_aid, refs in chosen_refs.items() if aid in refs
        ]
        co_count = len(co_cited_by)
        # Score: velocity scaled by relevance, plus co-citation boost.
        score = v_score * (entry.relevance_score / 10.0) + co_count * CO_CITATION_WEIGHT
        if score <= 0:
            continue

        why_parts = []
        if co_count:
            why_parts.append(
                f"cited by {co_count} of this week's selections "
                f"({', '.join(co_cited_by[:3])}{'...' if co_count > 3 else ''})"
            )
        if delta > 0:
            why_parts.append(f"citations rose by {delta} this week")
        if not why_parts:
            why_parts.append("activity in pool")

        rp = ResurfacedPaper(
            paper=entry.paper,
            citation_delta=delta,
            citations_now=int(row.get("citationCount") or 0),
            velocity=v_score,
            co_citation_count=co_count,
            co_cited_by=co_cited_by,
            why_now="; ".join(why_parts),
        )
        scored_pool.append((score, rp))

    scored_pool.sort(key=lambda t: t[0], reverse=True)
    return [rp for _, rp in scored_pool[:k]]
