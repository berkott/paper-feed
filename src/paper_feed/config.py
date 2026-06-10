from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class LikedPaper(BaseModel):
    arxiv_id: str
    note: str | None = None


class Interests(BaseModel):
    description: str
    liked_papers: list[LikedPaper] = Field(default_factory=list)
    # Items by these authors get a relevance floor applied after Pass A,
    # so they always survive the threshold and rank near the top.
    followed_authors: list[str] = Field(default_factory=list)
    # Items by these authors bypass scoring entirely and render in their
    # own digest section. Use sparingly — anything they post will appear.
    always_include_authors: list[str] = Field(default_factory=list)


class ArxivSource(BaseModel):
    enabled: bool = True
    categories: list[str] = Field(
        default_factory=lambda: ["cs.LG", "cs.AI", "cs.CL", "stat.ML"]
    )
    lookback_days: int = 7


class SemanticScholarSource(BaseModel):
    enabled: bool = True


class HFDailySource(BaseModel):
    enabled: bool = True
    lookback_days: int = 7


class OpenReviewSource(BaseModel):
    enabled: bool = False
    venues: list[str] = Field(default_factory=list)


class RSSFeed(BaseModel):
    url: str
    name: str
    # When set, this org/venue name is appended to every item's author list so
    # the feed can route into the always-include section (matched against
    # always_include_authors). Real per-entry authors, if any, are preserved.
    author: str = ""


class WebBlog(BaseModel):
    """Scraped static blog (academic sites without RSS)."""
    name: str
    index_url: str
    # CSS selector for each post link/card on the index page.
    # Default targets common patterns; override per-site as needed.
    item_selector: str = "a"
    # Selectors relative to each item (or, if item_selector is "a", relative to
    # the parent of the anchor). Empty string = skip / use heuristic.
    title_selector: str = ""
    date_selector: str = ""
    excerpt_selector: str = ""
    # When set, this selector's text is parsed as comma-separated author
    # names (with optional trailing "(YYYY)" year stripped). Used for
    # curated lists like Davis Brown's paper feed where each item's real
    # authors are inline rather than the blog owner.
    authors_selector: str = ""
    # Page-level date used when per-item date_selector finds nothing — for
    # sites that publish month-issue style (e.g. "Paper Feed: May 2026").
    page_date_selector: str = ""
    # Default author for every post (most academic blogs are single-author).
    author: str = ""
    lookback_days: int = 30
    # Set true for sites that use DD/MM/YYYY (most non-US orgs).
    date_dayfirst: bool = False


class Sources(BaseModel):
    arxiv: ArxivSource = Field(default_factory=ArxivSource)
    semantic_scholar: SemanticScholarSource = Field(default_factory=SemanticScholarSource)
    huggingface_daily: HFDailySource = Field(default_factory=HFDailySource)
    openreview: OpenReviewSource = Field(default_factory=OpenReviewSource)
    rss: list[RSSFeed] = Field(default_factory=list)
    web_blogs: list[WebBlog] = Field(default_factory=list)


class Models(BaseModel):
    score: str = "claude-haiku-4-5"
    select: str = "claude-sonnet-4-6"
    summarize: str = "claude-haiku-4-5"


class Pipeline(BaseModel):
    this_week_count: int = 25
    resurface_count: int = 10
    resurface_window_days: int = 90
    score_threshold: int = 6
    score_batch_size: int = 50
    models: Models = Field(default_factory=Models)


class Config(BaseModel):
    interests: Interests
    sources: Sources = Field(default_factory=Sources)
    pipeline: Pipeline = Field(default_factory=Pipeline)


def load(path: Path) -> Config:
    data = yaml.safe_load(path.read_text())
    return Config.model_validate(data)
