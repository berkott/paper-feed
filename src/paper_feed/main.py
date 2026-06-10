from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from paper_feed import config as cfg
from paper_feed import digest
from paper_feed import resurface
from paper_feed import state as st
from paper_feed.dedup import dedup
from paper_feed.models import IncludedItem, Paper
from paper_feed.rank import Ranker, matches_author
from paper_feed.semantic_scholar import SemanticScholarClient
from paper_feed.sources.arxiv import ArxivSource
from paper_feed.sources.base import Source
from paper_feed.sources.hf_daily import HFDailySource
from paper_feed.sources.openreview import OpenReviewSource
from paper_feed.sources.rss import RSSSource
from paper_feed.sources.web_blog import WebBlogSource


def _build_sources(config: cfg.Config) -> list[Source]:
    sources: list[Source] = []
    if config.sources.arxiv.enabled:
        sources.append(ArxivSource(categories=config.sources.arxiv.categories))
    if config.sources.huggingface_daily.enabled:
        sources.append(HFDailySource(lookback_days=config.sources.huggingface_daily.lookback_days))
    if config.sources.openreview.enabled and config.sources.openreview.venues:
        sources.append(OpenReviewSource(venues=config.sources.openreview.venues))
    for feed in config.sources.rss:
        sources.append(RSSSource(url=feed.url, feed_name=feed.name, author=feed.author))
    for blog in config.sources.web_blogs:
        sources.append(
            WebBlogSource(
                name=blog.name,
                index_url=blog.index_url,
                item_selector=blog.item_selector,
                title_selector=blog.title_selector,
                date_selector=blog.date_selector,
                excerpt_selector=blog.excerpt_selector,
                page_date_selector=blog.page_date_selector,
                authors_selector=blog.authors_selector,
                author=blog.author,
                lookback_days=blog.lookback_days,
                date_dayfirst=blog.date_dayfirst,
            )
        )
    return sources


async def _fetch_all(sources: list[Source], since: datetime) -> list[Paper]:
    results = await asyncio.gather(
        *(s.fetch(since) for s in sources), return_exceptions=True
    )
    out: list[Paper] = []
    for src, res in zip(sources, results):
        if isinstance(res, Exception):
            print(f"  ! {src.name} failed: {res!r}")
        else:
            print(f"  · {src.name}: {len(res)} papers")
            out.extend(res)
    return out


async def run(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    state_dir = Path(args.state_dir)
    digests_dir = Path(args.digests_dir)

    config = cfg.load(config_path)
    state = st.load(state_dir)

    enabled = [
        n
        for n, on in [
            ("arxiv", config.sources.arxiv.enabled),
            ("semantic_scholar", config.sources.semantic_scholar.enabled),
            ("hf_daily", config.sources.huggingface_daily.enabled),
            ("openreview", config.sources.openreview.enabled),
        ]
        if on
    ]
    print(
        f"config: {len(config.interests.liked_papers)} liked papers · "
        f"{len(config.interests.followed_authors)} followed · "
        f"{len(config.interests.always_include_authors)} always-include · "
        f"sources enabled: {', '.join(enabled)} "
        f"(+{len(config.sources.rss)} RSS, +{len(config.sources.web_blogs)} blogs)"
    )
    print(
        f"state: pool={len(state.pool)}  seen={len(state.seen)}  "
        f"citation_series={len(state.citations)}"
    )

    if args.dry_run:
        print("--dry-run: stopping after config + state load.")
        return 0

    sources = _build_sources(config)
    lookback_days = config.sources.arxiv.lookback_days
    since = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    print(f"\nfetching papers since {since.date()} ({lookback_days}d lookback)...")
    raw = await _fetch_all(sources, since)
    print(f"  total raw: {len(raw)}")

    deduped = dedup(raw)
    print(f"  after dedup: {len(deduped)}")
    deduped = [p for p in deduped if p.id not in state.seen]
    print(f"  after drop-seen: {len(deduped)}")

    always_authors = config.interests.always_include_authors
    always_include: list[IncludedItem] = []
    rest: list[Paper] = []
    if always_authors:
        for p in deduped:
            if matched := matches_author(p.authors, always_authors):
                always_include.append(IncludedItem(paper=p, matched_author=matched))
            else:
                rest.append(p)
        print(
            f"  always-include: {len(always_include)} from "
            f"{len(always_authors)} followed authors; rest: {len(rest)}"
        )
    else:
        rest = deduped

    stats = {"raw": len(raw), "deduped": len(deduped), "always_include": len(always_include)}

    if args.fetch_only:
        print("--fetch-only: stopping after fetch + dedup.")
        return 0

    if args.limit:
        print(f"  --limit: truncating to {args.limit} items")
        rest = rest[: args.limit]

    print("\nranking...")
    ranker = Ranker(config)
    survivors = await ranker.score_all(rest)
    stats["survivors"] = len(survivors)
    chosen = await ranker.select_top(survivors)
    chosen = await ranker.summarize(chosen)
    always_include = await ranker.summarize_included(always_include)

    chosen_ids = {c.paper.id for c in chosen}
    chosen_ids.update(i.paper.id for i in always_include)
    resurfaced = []
    if config.sources.semantic_scholar.enabled and not args.no_resurface:
        print("\nresurface (citations + co-citation)...")
        try:
            async with SemanticScholarClient() as ss:
                resurface.update_pool(
                    state,
                    survivors,
                    chosen_ids,
                    window_days=config.pipeline.resurface_window_days,
                )
                resurfaced = await resurface.compute(
                    ss, state, chosen, k=config.pipeline.resurface_count
                )
            print(f"  resurfaced {len(resurfaced)} papers")
        except Exception as e:
            print(f"  ! resurface failed ({type(e).__name__}: {e}); skipping section")
            resurfaced = []

    print("\nwriting digest...")
    out = digest.write(
        digests_dir,
        chosen,
        resurfaced=resurfaced,
        always_include=always_include,
        stats=stats,
    )
    print(f"  wrote {out}")

    seen_ids = set(state.seen)
    for c in chosen:
        seen_ids.add(c.paper.id)
    for i in always_include:
        seen_ids.add(i.paper.id)
    state.seen = sorted(seen_ids)
    st.save(state_dir, state)

    u = ranker.usage
    print(
        f"\ntoken usage: in={u.input_tokens:,} (cache_read={u.cache_read:,}, "
        f"cache_create={u.cache_create:,}) out={u.output_tokens:,}"
    )
    return 0


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="paper-feed", description="Weekly paper digest.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--state-dir", default="state")
    parser.add_argument("--digests-dir", default="digests")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config + state, print summary, exit.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Run fetch + dedup, print counts, exit (no LLM calls).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Truncate candidates to N papers before ranking (smoke test).",
    )
    parser.add_argument(
        "--no-resurface",
        action="store_true",
        help="Skip the resurface (Semantic Scholar) step.",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
