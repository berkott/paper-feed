"""Scraper for static academic blogs without RSS feeds.

The index page is parsed with optional CSS selectors. For each post card we
extract a link, title, date, and excerpt; if a selector is empty, falls back
to a heuristic (look inside the matched element for the obvious thing).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup, Tag
from dateutil import parser as dateparser

_META_REFRESH_URL_RE = re.compile(r"url\s*=\s*([^;\s'\"]+)", re.IGNORECASE)

from paper_feed.models import Paper
from paper_feed.sources.base import Source


def _text(el: Tag | None) -> str:
    if el is None:
        return ""
    return " ".join(el.get_text(" ", strip=True).split())


def _select_one(el: Tag, selector: str) -> Tag | None:
    if not selector:
        return None
    try:
        match = el.select_one(selector)
        if match is not None:
            return match
        # Fallback: closest preceding sibling matching selector (for Distill-
        # style layouts where a `.date` div precedes a group of post anchors).
        return _preceding_sibling_match(el, selector)
    except Exception:
        return None


def _preceding_sibling_match(el: Tag, selector: str) -> Tag | None:
    parent = el.parent
    if parent is None:
        return None
    try:
        candidate_ids = {id(c) for c in parent.select(selector)}
    except Exception:
        return None
    if not candidate_ids:
        return None
    matched: Tag | None = None
    for child in parent.children:
        if not getattr(child, "name", None):
            continue
        if child is el:
            return matched
        if id(child) in candidate_ids:
            matched = child  # type: ignore[assignment]
    return matched


def _find_date(text: str, dayfirst: bool = False) -> datetime | None:
    if not text:
        return None
    try:
        # fuzzy=True picks a date out of "Essay · April 10, 2026" etc.
        dt = dateparser.parse(
            text, fuzzy=True, dayfirst=dayfirst, default=datetime(2000, 1, 1)
        )
        if dt.year < 2000:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, OverflowError):
        return None


def _meta_refresh_target(html: str, current_url: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    meta = soup.find(
        "meta", attrs={"http-equiv": re.compile(r"^refresh$", re.IGNORECASE)}
    )
    if meta is None:
        return None
    content = meta.get("content") or ""
    m = _META_REFRESH_URL_RE.search(content)
    if not m:
        return None
    return urljoin(current_url, m.group(1))


_AUTHORS_TRAILING_YEAR_RE = re.compile(r"\s*\(\s*\d{4}\s*\)\s*$")
_AUTHORS_BRACKET_ELLIPSIS_RE = re.compile(r"\[\.\.\.\]")


def _parse_authors(text: str) -> list[str]:
    """Parse 'Name1, Name2, ..., NameN (2026)' into a list of names."""
    if not text:
        return []
    text = _AUTHORS_TRAILING_YEAR_RE.sub("", text.strip())
    text = _AUTHORS_BRACKET_ELLIPSIS_RE.sub("", text)
    parts = [p.strip() for p in text.split(",")]
    return [p for p in parts if p and len(p) >= 2]


def _heuristic_title(item: Tag) -> str:
    for tag in ("h1", "h2", "h3", "h4"):
        if (h := item.find(tag)) is not None:
            return _text(h)
    return _text(item.find("a"))


class WebBlogSource(Source):
    def __init__(
        self,
        name: str,
        index_url: str,
        item_selector: str = "a",
        title_selector: str = "",
        date_selector: str = "",
        excerpt_selector: str = "",
        page_date_selector: str = "",
        authors_selector: str = "",
        author: str = "",
        lookback_days: int = 30,
        date_dayfirst: bool = False,
    ):
        self.feed_name = name
        self.name = f"web_blog:{name}"
        self.index_url = index_url
        self.item_selector = item_selector or "a"
        self.title_selector = title_selector
        self.date_selector = date_selector
        self.excerpt_selector = excerpt_selector
        self.page_date_selector = page_date_selector
        self.authors_selector = authors_selector
        self.author = author
        self.lookback_days = lookback_days
        self.date_dayfirst = date_dayfirst

    async def fetch(self, since: datetime) -> list[Paper]:
        # Blogs publish infrequently; respect the per-blog lookback even if the
        # global `since` is more recent.
        own_since = datetime.now(timezone.utc) - timedelta(days=self.lookback_days)
        cutoff = min(since, own_since)
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "paper-feed/0.1"},
        ) as client:
            resp = await client.get(self.index_url)
            resp.raise_for_status()
            base_url = str(resp.url)
            # Follow <meta http-equiv="refresh"> redirects (e.g. Davis Brown's
            # paper-feed `index.html` points at the current month's file).
            for _ in range(3):
                meta_url = _meta_refresh_target(resp.text, base_url)
                if not meta_url or meta_url == base_url:
                    break
                resp = await client.get(meta_url)
                resp.raise_for_status()
                base_url = str(resp.url)
        soup = BeautifulSoup(resp.text, "html.parser")
        items = soup.select(self.item_selector)
        page_date: datetime | None = None
        if self.page_date_selector:
            page_el = soup.select_one(self.page_date_selector)
            if page_el is not None:
                page_date = _find_date(_text(page_el), dayfirst=self.date_dayfirst)
        out: list[Paper] = []
        seen_urls: set[str] = set()
        for item in items:
            link_tag = item if item.name == "a" else item.find("a")
            if link_tag is None:
                continue
            href = link_tag.get("href")
            if not href or href.startswith(("#", "mailto:", "javascript:")):
                continue
            url = urljoin(base_url, href)
            if url in seen_urls:
                continue
            seen_urls.add(url)

            title_el = _select_one(item, self.title_selector)
            title = _text(title_el) if title_el is not None else _heuristic_title(item)
            if not title or len(title) < 4:
                continue

            date_el = _select_one(item, self.date_selector)
            date_text = _text(date_el) if date_el is not None else _text(item)
            published = _find_date(date_text, dayfirst=self.date_dayfirst)
            if published is None:
                published = page_date
            if published is None:
                # No date — skip rather than show stale content from the index.
                continue
            if published < cutoff:
                continue

            excerpt_el = _select_one(item, self.excerpt_selector)
            excerpt = _text(excerpt_el) if excerpt_el is not None else ""

            if self.authors_selector:
                authors_el = _select_one(item, self.authors_selector)
                authors = _parse_authors(_text(authors_el)) if authors_el else []
            elif self.author:
                authors = [self.author]
            else:
                authors = []
            pid = f"web_blog:{self.feed_name}:{url}"
            out.append(
                Paper(
                    id=pid,
                    title=title,
                    authors=authors,
                    abstract=excerpt,
                    published=published,
                    url=url,
                    sources=[self.name],
                    extra={
                        "kind": "post",
                        "blog_name": self.feed_name,
                    },
                )
            )
        return out
