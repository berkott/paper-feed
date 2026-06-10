from __future__ import annotations

from datetime import datetime, timezone

import feedparser
import httpx

from paper_feed.dedup import extract_arxiv_id
from paper_feed.models import Paper
from paper_feed.sources.base import Source


def _entry_to_paper(entry, feed_name: str, author: str = "") -> Paper | None:
    title = " ".join((entry.get("title") or "").split())
    if not title:
        return None
    link = entry.get("link") or entry.get("id") or ""
    summary = " ".join((entry.get("summary") or entry.get("description") or "").split())
    if hasattr(entry, "published_parsed") and entry.published_parsed:
        published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
    elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
        published = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)
    else:
        published = datetime.now(timezone.utc)

    arxiv_id = extract_arxiv_id(link)
    if arxiv_id:
        pid = f"arxiv:{arxiv_id}"
    else:
        # Stable id from URL.
        pid = f"rss:{feed_name}:{link}"

    authors = []
    if hasattr(entry, "authors"):
        authors = [a.get("name", "") for a in entry.authors if a.get("name")]
    elif entry.get("author"):
        authors = [entry["author"]]

    # Append the org/venue override so always-include routing can match it
    # while keeping any real per-entry authors for display.
    if author and author not in authors:
        authors.append(author)

    return Paper(
        id=pid,
        title=title,
        authors=authors,
        abstract=summary,
        published=published,
        url=link,
        sources=[f"rss:{feed_name}"],
        arxiv_id=arxiv_id,
        extra={"rss_feed": feed_name},
    )


class RSSSource(Source):
    def __init__(self, url: str, feed_name: str, author: str = ""):
        self.url = url
        self.name = f"rss:{feed_name}"
        self.feed_name = feed_name
        self.author = author

    async def fetch(self, since: datetime) -> list[Paper]:
        async with httpx.AsyncClient(
            timeout=30.0, follow_redirects=True, headers={"User-Agent": "paper-feed/0.1"}
        ) as client:
            resp = await client.get(self.url)
            resp.raise_for_status()
        feed = feedparser.parse(resp.text)
        papers: list[Paper] = []
        for entry in feed.entries:
            p = _entry_to_paper(entry, self.feed_name, self.author)
            if p is None:
                continue
            if p.published >= since:
                papers.append(p)
        return papers
