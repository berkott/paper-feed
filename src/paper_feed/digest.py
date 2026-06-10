from __future__ import annotations

from datetime import datetime
from pathlib import Path

from paper_feed.models import ChosenPaper, IncludedItem, ResurfacedPaper


def _author_str(authors: list[str]) -> str:
    if not authors:
        return "(no authors)"
    head = ", ".join(authors[:3])
    return head + (" et al." if len(authors) > 3 else "")


def write(
    digests_dir: Path,
    chosen: list[ChosenPaper],
    resurfaced: list[ResurfacedPaper],
    stats: dict,
    always_include: list[IncludedItem] | None = None,
    today: datetime | None = None,
) -> Path:
    today = today or datetime.now()
    always_include = always_include or []
    digests_dir.mkdir(parents=True, exist_ok=True)
    out = digests_dir / f"{today.date().isoformat()}.md"

    lines: list[str] = []
    lines.append(f"# Paper Feed — Week of {today.date().isoformat()}")
    lines.append("")
    lines.append(
        f"> {stats.get('raw', 0)} fetched · {stats.get('deduped', 0)} deduped · "
        f"{stats.get('survivors', 0)} above threshold · "
        f"{len(chosen)} selected · {len(resurfaced)} resurfaced"
        + (f" · {len(always_include)} from authors I follow" if always_include else "")
    )
    lines.append("")

    if always_include:
        lines.append("## From authors I follow")
        lines.append("")
        for i, item in enumerate(always_include, 1):
            published = item.paper.published.date().isoformat()
            sources = ", ".join(item.paper.sources)
            kind = item.paper.extra.get("kind", "paper")
            lines.append(f"**{i}. [{item.paper.title}]({item.paper.url})**  ")
            lines.append(
                f"{_author_str(item.paper.authors)} · {published} · "
                f"_{sources}_ · {kind}  "
            )
            lines.append(f"*Matched*: {item.matched_author}  ")
            if item.tldr:
                lines.append(f"*TL;DR*: {item.tldr}")
            lines.append("")

    by_theme: dict[str, list[ChosenPaper]] = {}
    theme_order: list[str] = []
    for c in chosen:
        if c.theme not in by_theme:
            by_theme[c.theme] = []
            theme_order.append(c.theme)
        by_theme[c.theme].append(c)

    lines.append("## This Week")
    lines.append("")
    n = 0
    for theme in theme_order:
        papers = by_theme[theme]
        lines.append(f"### {theme} ({len(papers)})")
        lines.append("")
        for c in papers:
            n += 1
            published = c.paper.published.date().isoformat()
            sources = ", ".join(c.paper.sources)
            extras = []
            if (votes := c.paper.extra.get("hf_votes")) is not None:
                extras.append(f"HF: {votes}↑")
            extras_str = (" · " + " · ".join(extras)) if extras else ""
            lines.append(f"**{n}. [{c.paper.title}]({c.paper.url})**  ")
            lines.append(
                f"{_author_str(c.paper.authors)} · {published} · "
                f"_{sources}_{extras_str}  "
            )
            lines.append(f"*Why*: {c.why_chosen}  ")
            if c.tldr:
                lines.append(f"*TL;DR*: {c.tldr}")
            lines.append("")

    if resurfaced:
        lines.append("## Resurfaced (past 90d, gaining traction)")
        lines.append("")
        for i, r in enumerate(resurfaced, 1):
            published = r.paper.published.date().isoformat()
            prev = r.citations_now - r.citation_delta
            lines.append(f"**{i}. [{r.paper.title}]({r.paper.url})**  ")
            lines.append(f"{_author_str(r.paper.authors)} · published {published}  ")
            lines.append(
                f"*Citations*: {prev} → {r.citations_now} (+{r.citation_delta})  "
            )
            lines.append(f"*Why now*: {r.why_now}")
            lines.append("")

    out.write_text("\n".join(lines))
    return out
