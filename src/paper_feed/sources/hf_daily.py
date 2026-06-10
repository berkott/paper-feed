from __future__ import annotations

from datetime import datetime, timezone

import httpx

from paper_feed.models import Paper
from paper_feed.sources.base import Source

API = "https://huggingface.co/api/daily_papers"


def _entry_to_paper(entry: dict) -> Paper | None:
    paper = entry.get("paper") or {}
    arxiv_id = paper.get("id")
    if not arxiv_id:
        return None
    title = entry.get("title") or paper.get("title") or ""
    summary = paper.get("summary") or ""
    authors = [a.get("name", "") for a in (paper.get("authors") or [])]
    pub_str = entry.get("publishedAt") or paper.get("publishedAt")
    try:
        published = (
            datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
            if pub_str
            else datetime.now(timezone.utc)
        )
    except ValueError:
        published = datetime.now(timezone.utc)
    return Paper(
        id=f"arxiv:{arxiv_id}",
        title=" ".join(title.split()),
        authors=authors,
        abstract=" ".join(summary.split()),
        published=published,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        sources=["hf_daily"],
        arxiv_id=arxiv_id,
        extra={
            "hf_votes": paper.get("upvotes"),
            "hf_url": f"https://huggingface.co/papers/{arxiv_id}",
        },
    )


class HFDailySource(Source):
    name = "hf_daily"

    def __init__(self, lookback_days: int = 7):
        self.lookback_days = lookback_days

    async def fetch(self, since: datetime) -> list[Paper]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(API)
            resp.raise_for_status()
            data = resp.json()
        papers: list[Paper] = []
        for entry in data:
            p = _entry_to_paper(entry)
            if p is None:
                continue
            if p.published >= since:
                papers.append(p)
        return papers
