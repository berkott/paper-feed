from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import feedparser
import httpx

from paper_feed.models import Paper
from paper_feed.sources.base import Source

ARXIV_API = "https://export.arxiv.org/api/query"
RATE_LIMIT_SECONDS = 3.0


def _date_str(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def _strip_version(arxiv_id: str) -> str:
    if "v" in arxiv_id:
        base, _, _ = arxiv_id.rpartition("v")
        if base:
            return base
    return arxiv_id


def _entry_to_paper(entry) -> Paper:
    raw_id = entry.id.rsplit("/", 1)[-1]
    arxiv_id = _strip_version(raw_id)
    primary = getattr(entry, "arxiv_primary_category", None)
    return Paper(
        id=f"arxiv:{arxiv_id}",
        title=" ".join(entry.title.split()),
        authors=[a.name for a in getattr(entry, "authors", [])],
        abstract=" ".join(entry.summary.split()),
        published=datetime(*entry.published_parsed[:6], tzinfo=timezone.utc),
        url=f"https://arxiv.org/abs/{arxiv_id}",
        sources=["arxiv"],
        arxiv_id=arxiv_id,
        extra={
            "arxiv_categories": [t["term"] for t in getattr(entry, "tags", [])],
            "arxiv_primary_category": primary["term"] if primary else None,
            "arxiv_pdf": f"https://arxiv.org/pdf/{arxiv_id}",
        },
    )


class ArxivSource(Source):
    name = "arxiv"

    def __init__(self, categories: list[str], page_size: int = 200):
        self.categories = categories
        self.page_size = page_size

    async def fetch(self, since: datetime) -> list[Paper]:
        cat_query = " OR ".join(f"cat:{c}" for c in self.categories)
        until = datetime.now(timezone.utc)
        search_query = (
            f"({cat_query}) AND submittedDate:[{_date_str(since)} TO {_date_str(until)}]"
        )

        all_papers: list[Paper] = []
        headers = {"User-Agent": "paper-feed/0.1 (https://github.com/; mailto:berk@example)"}
        async with httpx.AsyncClient(timeout=60.0, headers=headers) as client:
            start = 0
            while True:
                params = {
                    "search_query": search_query,
                    "start": start,
                    "max_results": self.page_size,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                }
                resp = await self._get_with_retry(client, params)
                feed = feedparser.parse(resp.text)
                if not feed.entries:
                    break
                for entry in feed.entries:
                    try:
                        all_papers.append(_entry_to_paper(entry))
                    except (AttributeError, TypeError) as e:
                        print(f"  arxiv: skipped malformed entry: {e}")
                if len(feed.entries) < self.page_size:
                    break
                start += self.page_size
                await asyncio.sleep(RATE_LIMIT_SECONDS)
        return all_papers

    async def _get_with_retry(
        self, client: httpx.AsyncClient, params: dict, max_attempts: int = 5
    ) -> httpx.Response:
        delay = RATE_LIMIT_SECONDS
        for attempt in range(max_attempts):
            resp = await client.get(ARXIV_API, params=params)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 503):
                wait = delay * (2**attempt)
                print(f"  arxiv: {resp.status_code}, retrying in {wait:.0f}s")
                await asyncio.sleep(wait)
                continue
            resp.raise_for_status()
        resp.raise_for_status()
        return resp
