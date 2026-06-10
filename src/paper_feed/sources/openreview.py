"""OpenReview source — minimal v1.

Pulls recent submissions from configured venues. The OpenReview API v2 is
poorly documented and venue submission queries vary by year, so this
intentionally fetches the latest N submissions per venue and lets the
ranker filter. If a venue has no public submissions yet, returns [].
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from paper_feed.models import Paper
from paper_feed.sources.base import Source

API = "https://api2.openreview.net/notes/search"


def _to_paper(note: dict) -> Paper | None:
    content = note.get("content") or {}

    def _val(key: str) -> str:
        v = content.get(key)
        if isinstance(v, dict):
            return v.get("value", "")
        return v or ""

    title = _val("title")
    abstract = _val("abstract")
    authors_raw = content.get("authors") or {}
    if isinstance(authors_raw, dict):
        authors = authors_raw.get("value", []) or []
    else:
        authors = authors_raw or []
    if not title:
        return None

    nid = note.get("id") or ""
    cdate = note.get("cdate")
    if cdate:
        published = datetime.fromtimestamp(cdate / 1000, tz=timezone.utc)
    else:
        published = datetime.now(timezone.utc)

    return Paper(
        id=f"openreview:{nid}",
        title=" ".join(title.split()),
        authors=authors,
        abstract=" ".join(abstract.split()),
        published=published,
        url=f"https://openreview.net/forum?id={nid}",
        sources=["openreview"],
        extra={"openreview_id": nid, "openreview_venue": _val("venue")},
    )


class OpenReviewSource(Source):
    name = "openreview"

    def __init__(self, venues: list[str], limit_per_venue: int = 100):
        self.venues = venues
        self.limit_per_venue = limit_per_venue

    async def fetch(self, since: datetime) -> list[Paper]:
        if not self.venues:
            return []
        papers: list[Paper] = []
        async with httpx.AsyncClient(timeout=60.0) as client:
            for venue in self.venues:
                params = {
                    "term": "*",
                    "type": "all",
                    "content": "all",
                    "venue": venue,
                    "limit": self.limit_per_venue,
                    "sort": "cdate:desc",
                }
                try:
                    resp = await client.get(API, params=params)
                    resp.raise_for_status()
                    notes = (resp.json() or {}).get("notes") or []
                except (httpx.HTTPError, ValueError) as e:
                    print(f"  ! openreview venue {venue}: {e!r}")
                    continue
                for note in notes:
                    p = _to_paper(note)
                    if p and p.published >= since:
                        papers.append(p)
        return papers
