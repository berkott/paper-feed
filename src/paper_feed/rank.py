from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, TextBlockParam

from paper_feed import config as cfg
from paper_feed.models import ChosenPaper, IncludedItem, Paper, ScoredPaper, Scores

SCORE_CONCURRENCY = 2
SUMMARY_CONCURRENCY = 2
FOLLOWED_AUTHOR_RELEVANCE_FLOOR = 8


def _norm_author(name: str) -> str:
    return " ".join(name.lower().split())


def _has_summarizable_abstract(paper: Paper) -> bool:
    """Heuristic: skip TL;DR for items where the 'abstract' is just an author
    list / date stub. These are common from blog scrapers that only get author
    metadata from the index page (e.g. Davis Brown's monthly Paper Feed)."""
    abstract = (paper.abstract or "").strip()
    if len(abstract) < 100:
        return False
    # Author-list-only patterns: "Name, Name, Name (2026)" with little else.
    word_count = len(abstract.split())
    if word_count < 15:
        return False
    return True


def matches_author(item_authors: list[str], targets: list[str]) -> str | None:
    if not targets:
        return None
    target_set = {_norm_author(t): t for t in targets if t.strip()}
    for a in item_authors:
        canonical = target_set.get(_norm_author(a))
        if canonical is not None:
            return canonical
    return None


SCORING_INSTRUCTIONS = """\
You evaluate ML / AI research items (papers, blog posts, articles) for a \
researcher with specific interests. Items may be arxiv papers, conference \
submissions, lab blog posts, or curated newsletters. For each item, score \
it 0-10 on three independent axes:

# Relevance (0-10)
How well the item matches the researcher's interest profile below. \
Use only the profile to decide what counts as relevant — do not assume \
exclusions that aren't stated. Calibration anchors:
- 9-10: A core topic of the profile, with substantive technical content.
- 7-8: Adjacent or partially relevant; touches a profile topic but isn't \
the main contribution, OR it's on a core topic but at a survey / position \
level rather than a technical advance.
- 4-6: Tangentially related; mentions a relevant area but the contribution \
is in a different field, OR the profile mentions the area only in passing.
- 0-3: Off-topic for the profile. Pure-engineering or applied work in areas \
the profile doesn't mention falls here.

# Novelty (0-10)
How new the contribution is — does it introduce a new idea, framework, \
or empirical finding, or is it incremental? Calibration anchors:
- 9-10: A genuinely new framing, problem, or method that the field hasn't \
seen before. Rare. Reserve for surprising results or paradigm shifts.
- 7-8: A meaningful methodological or empirical extension; clear delta \
from prior work.
- 4-6: A reasonable but predictable next step; new combination of existing \
techniques; new benchmark or new dataset for an existing problem.
- 0-3: Yet-another-benchmark, yet-another-prompting-trick, yet-another- \
fine-tuning paper. Slight variations on standard recipes. Re-tooling of \
known methods on a slightly different domain.

# Importance (0-10)
Likely impact on the field — would researchers cite this widely? Does it \
change how people think or what they do next? Signal-amplified by:
- Venue / publication track (NeurIPS, ICML, ICLR, top alignment / interp \
labs, recognized blog series).
- Author track record (frontier labs, prolific researchers in the area).
- Surprising or unintuitive results that overturn conventional wisdom.
- A new framing or formalism that other papers will likely build on.
- Empirical scale / rigor (large-scale ablations, careful baselines).

Calibration anchors:
- 9-10: Likely to be a foundational reference; from a top lab with \
surprising findings, or solves a long-standing open problem.
- 7-8: Solid contribution from a credible source; will get cited within \
its subfield.
- 4-6: Standard quality work; useful but unlikely to drive future research.
- 0-3: Limited rigor; narrow scope; unlikely to influence future work.

# Discernment
Be calibrated, not generous. The researcher will only see the top ~25 \
items per week. Most items should score 3-6 across all axes. Reserve 8+ \
for items that are genuinely strong on the relevant axis. A score of 9 \
or 10 should be rare across thousands of items.

Items tagged `(followed_author=<name>)` are by researchers the user \
follows closely; if the content is relevant to the profile, weight \
their work toward the higher end of relevance and importance. If \
the content is off-topic for the profile, do not boost — being a \
followed author doesn't make off-topic work relevant.

# Worked examples (calibration)

The relevance scores below assume a profile that emphasizes AI safety, \
mechanistic interpretability, deep learning theory, and broader AI / \
governance content. For a different profile, relevance would shift; \
novelty and importance are more profile-independent.

Example 1: "Sparse Autoencoder Feature Absorption: Why Some Features \
Eat Others During Training" (mech interp paper, alignment lab, \
surprising negative result about a popular method).
- relevance: 9 — core mech interp / SAE territory if SAEs are listed
- novelty: 7 — refines understanding of a known phenomenon
- importance: 8 — likely to influence how SAE researchers train features

Example 2: "Compute-Optimal Scaling Laws Under Data-Constrained Regimes" \
(DL theory, scaling laws, top group).
- relevance: 9 if scaling laws are listed
- novelty: 7 — meaningful extension of Chinchilla-style analysis
- importance: 8 — will be widely cited in scaling / data-efficiency work

Example 3: "Faster CUDA Kernels for MoE Inference" (pure systems work).
- relevance: 2 if the profile is theory/safety focused and doesn't \
mention systems
- novelty: 6 — solid engineering contribution
- importance: 5 — useful within its niche

Example 4: "Detecting Sandbagging in Frontier Models via Internal-State \
Probes" (eval methodology, deception detection).
- relevance: 9 if sandbagging / deception evals are listed
- novelty: 8 — new probe-based detection approach
- importance: 8 — high-impact for control / oversight research

Example 5: "Constitutional AI Classifiers: A Defense Against Universal \
Jailbreaks" (safety, red-teaming, from a top alignment-focused lab).
- relevance: 8 if red-teaming / control protocols are listed
- novelty: 7 — new defense framework
- importance: 9 — concrete deployable defense; likely heavily cited

Example 6: "GLUE++: A New Benchmark Suite for English NLP" (yet \
another general-NLP benchmark, no theoretical insight).
- relevance: 2 if profile is research-oriented and doesn't mention NLP \
benchmarks specifically
- novelty: 2 — incremental benchmark extension
- importance: 3 — narrow scope

Example 7: "End-to-End Imitation Learning for Manipulation on Physical \
Robots" (robotics / vision paper, real-hardware demonstration).
- relevance: 6 if the profile mentions wanting "latest developments in \
robotics / vision"; 2 otherwise
- novelty: 6 — a reasonable methodological extension
- importance: 6 — useful for robotics community, mainstream impact

Example 8: "Open Problems in AI Governance: A Field Survey" (policy / \
governance position paper).
- relevance: 6 if the profile mentions governance / policy / AI risks; \
2 otherwise
- novelty: 4 — synthesis paper, not new findings
- importance: 6 — useful as a reference document

Example 9: "An Autonomous Research Agent for ML Hyperparameter Search" \
(agentic AI, research automation).
- relevance: 8 if profile lists self-improving AI / autoresearcher
- novelty: 7 — new agent architecture
- importance: 7 — moderate impact within agent / autoML communities

Example 10: "Reinforcement Learning from AI Feedback: A Comparative \
Study of Variants" (RLAIF methodology comparison).
- relevance: 8 if profile lists RLAIF / RL from AI feedback
- novelty: 6 — comparative study, not a new method
- importance: 7 — useful empirical reference

# Output format
Output a JSON array (and ONLY that array, no prose, no markdown fences). \
Each element MUST have exactly these fields:
{"id": "<item id from input>", "relevance": <int>, "novelty": <int>, \
"importance": <int>, "why": "<one short clause if any score >= 7, else null>"}

The order in your output array MUST match the order of the input items.
Do not skip items. Do not add commentary outside the JSON array.
"""

SELECT_INSTRUCTIONS = """\
Pick the {k} most worthwhile items from the list below for the researcher to \
read this week. Items may be papers, blog posts, or articles. They come \
pre-scored on relevance/novelty/importance, but use your own judgment — high \
scores are a signal, not a verdict.

Constraints:
- Diversity: don't pick more than 6 items on any narrow subtopic. Spread \
across the researcher's interests.
- Theme grouping: organize the {k} picks into 5-10 named themes. Theme names \
should be specific (e.g. "SAE feature absorption", not "interpretability").
- Each pick gets a one-line "why this matters" tailored to the researcher's \
profile — not a generic summary.

Output JSON only, no prose:
{{"themes": [{{"name": "<theme>", "papers": [{{"id": "<item id>", "why": \
"<one line>"}}]}}]}}
"""

SUMMARIZE_INSTRUCTIONS = """\
Write a 2-sentence TL;DR of this item (paper, blog post, or article). \
Sentence 1: what it does/argues. Sentence 2: the result or why it matters. \
Be precise; no fluff. Do not start with "This paper", "This post", or \
"The authors". Output the TL;DR text only, no preamble.
"""


def _interest_block(interests: cfg.Interests) -> str:
    lines = ["<researcher_profile>", interests.description.strip()]
    if interests.liked_papers:
        lines.append("\nPapers I've liked (as positive examples of my taste):")
        for lp in interests.liked_papers:
            note = f" — {lp.note}" if lp.note else ""
            lines.append(f"- arxiv:{lp.arxiv_id}{note}")
    if interests.followed_authors:
        lines.append("\nAuthors I follow closely (their work warrants extra attention):")
        for a in interests.followed_authors:
            lines.append(f"- {a}")
    if interests.always_include_authors:
        lines.append(
            "\nAuthors and venues whose work I want to see comprehensively "
            "(an indicator of my taste — items by these are auto-included "
            "separately, but their presence here calibrates what I value):"
        )
        for a in interests.always_include_authors:
            lines.append(f"- {a}")
    lines.append("</researcher_profile>")
    return "\n".join(lines)


ABSTRACT_CHAR_CAP = 4000


def _truncate_abstract(abstract: str) -> str:
    if not abstract or len(abstract) <= ABSTRACT_CHAR_CAP:
        return abstract or ""
    return abstract[:ABSTRACT_CHAR_CAP].rstrip() + " …[truncated]"


def _format_papers(papers: list[Paper], followed_authors: list[str] | None = None) -> str:
    followed_authors = followed_authors or []
    parts = []
    for i, p in enumerate(papers, 1):
        signals = []
        if (votes := p.extra.get("hf_votes")) is not None:
            signals.append(f"HF Daily votes: {votes}")
        if cats := p.extra.get("arxiv_categories"):
            signals.append(f"arxiv: {', '.join(cats[:3])}")
        if (or_score := p.extra.get("openreview_score")) is not None:
            signals.append(f"OpenReview score: {or_score}")
        if (kind := p.extra.get("kind")) and kind != "paper":
            signals.append(f"kind: {kind}")
        if matched := matches_author(p.authors, followed_authors):
            signals.append(f"followed_author={matched}")
        signal_str = f" ({' | '.join(signals)})" if signals else ""
        parts.append(
            f"[{i}] id: {p.id}{signal_str}\n"
            f"    title: {p.title}\n"
            f"    authors: {', '.join(p.authors[:5])}"
            f"{' et al.' if len(p.authors) > 5 else ''}\n"
            f"    abstract: {_truncate_abstract(p.abstract)}"
        )
    return "\n\n".join(parts)


def _parse_json_response(text: str, prefix: str) -> object:
    """Extract a JSON value from the model's response.

    Handles three formats:
    - Assistant-prefill continuation (text starts mid-value, missing the opener).
    - Pure JSON output.
    - JSON embedded in prose / markdown fences.

    Validates the result has the expected shape (list of dicts for arrays;
    dict for objects) so we don't return some random fragment.
    """
    text = text.strip()
    decoder = json.JSONDecoder()
    expected_type = list if prefix == "[" else dict
    candidates: list[str] = []
    # Prefill continuation: prepend the missing opener and try.
    if not text.startswith(prefix):
        candidates.append(prefix + text)
    # Try parsing from each occurrence of the opener in the response.
    for i, ch in enumerate(text):
        if ch == prefix:
            candidates.append(text[i:])
    last_error: json.JSONDecodeError | None = None
    for cand in candidates:
        try:
            obj, _ = decoder.raw_decode(cand)
        except json.JSONDecodeError as e:
            last_error = e
            continue
        if isinstance(obj, expected_type):
            return obj
    # Recovery: array with a malformed tail entry — truncate to last clean one.
    if prefix == "[":
        for cand in candidates:
            last_obj_end = cand.rfind("},")
            if last_obj_end != -1:
                try:
                    obj = json.loads(cand[: last_obj_end + 1] + "]")
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, list):
                    return obj
    raise last_error or json.JSONDecodeError("no valid JSON found", text, 0)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_create: int = 0

    def add(self, u) -> None:
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens
        self.cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        self.cache_create += getattr(u, "cache_creation_input_tokens", 0) or 0


class Ranker:
    def __init__(self, config: cfg.Config):
        self.config = config
        self.client = AsyncAnthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=6
        )
        self.usage = Usage()

    def _scoring_system(self) -> list[TextBlockParam]:
        return [
            {
                "type": "text",
                "text": (
                    SCORING_INSTRUCTIONS
                    + "\n"
                    + _interest_block(self.config.interests)
                ),
                "cache_control": {"type": "ephemeral"},
            }
        ]

    async def _score_batch(
        self, papers: list[Paper], sem: asyncio.Semaphore
    ) -> list[ScoredPaper]:
        async with sem:
            user_msg = "Score these items:\n\n" + _format_papers(
                papers, self.config.interests.followed_authors
            )
            messages: list[MessageParam] = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": "["},
            ]
            resp = await self.client.messages.create(
                model=self.config.pipeline.models.score,
                max_tokens=8192,
                system=self._scoring_system(),
                messages=messages,
            )
            self.usage.add(resp.usage)
            text = resp.content[0].text
            try:
                data = _parse_json_response(text, "[")
            except json.JSONDecodeError as e:
                print(f"  ! score batch JSON parse failed: {e}; truncated to {text[:200]!r}")
                return []

            id_to_paper = {p.id: p for p in papers}
            scored: list[ScoredPaper] = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                p = id_to_paper.get(item.get("id"))
                if p is None:
                    continue
                try:
                    scored.append(
                        ScoredPaper(
                            paper=p,
                            scores=Scores(
                                relevance=int(item["relevance"]),
                                novelty=int(item["novelty"]),
                                importance=int(item["importance"]),
                                why_short=item.get("why"),
                            ),
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            return scored

    async def score_all(self, papers: list[Paper]) -> list[ScoredPaper]:
        if not papers:
            return []
        batch_size = self.config.pipeline.score_batch_size
        batches = [
            papers[i : i + batch_size] for i in range(0, len(papers), batch_size)
        ]
        sem = asyncio.Semaphore(SCORE_CONCURRENCY)
        print(
            f"  scoring {len(papers)} papers in {len(batches)} batches "
            f"(concurrency {SCORE_CONCURRENCY})..."
        )
        results = await asyncio.gather(*(self._score_batch(b, sem) for b in batches))
        flat = [s for batch in results for s in batch]
        followed = self.config.interests.followed_authors
        boosted = 0
        if followed:
            for s in flat:
                if matches_author(s.paper.authors, followed):
                    if s.scores.relevance < FOLLOWED_AUTHOR_RELEVANCE_FLOOR:
                        s.scores.relevance = FOLLOWED_AUTHOR_RELEVANCE_FLOOR
                        boosted += 1
            if boosted:
                print(f"  boosted {boosted} items by followed authors to relevance≥{FOLLOWED_AUTHOR_RELEVANCE_FLOOR}")
        threshold = self.config.pipeline.score_threshold
        survivors = [s for s in flat if s.scores.max > threshold]
        print(
            f"  scored {len(flat)}; {len(survivors)} above threshold "
            f"(>{threshold})"
        )
        return survivors

    async def select_top(self, scored: list[ScoredPaper]) -> list[ChosenPaper]:
        if not scored:
            return []
        k = self.config.pipeline.this_week_count
        # Send top 2k by max-score so Pass B has a manageable list.
        candidates = sorted(scored, key=lambda s: s.scores.max, reverse=True)[: 2 * k]

        followed = self.config.interests.followed_authors
        rendered = []
        for s in candidates:
            tags = []
            if (kind := s.paper.extra.get("kind")) and kind != "paper":
                tags.append(f"kind={kind}")
            if matched := matches_author(s.paper.authors, followed):
                tags.append(f"followed_author={matched}")
            tag_str = f" ({' | '.join(tags)})" if tags else ""
            rendered.append(
                f"id: {s.paper.id}{tag_str}\n"
                f"  scores: rel={s.scores.relevance} nov={s.scores.novelty} "
                f"imp={s.scores.importance}"
                f"{' | ' + s.scores.why_short if s.scores.why_short else ''}\n"
                f"  title: {s.paper.title}\n"
                f"  abstract: {_truncate_abstract(s.paper.abstract)}"
            )
        user_msg = (
            f"Pick the top {k} items from this list of {len(candidates)} "
            f"candidates:\n\n" + "\n\n".join(rendered)
        )

        # Sonnet 4.6 doesn't support assistant-message prefill; rely on the
        # system prompt's "JSON only" instruction instead.
        messages: list[MessageParam] = [
            {"role": "user", "content": user_msg},
        ]
        system = [
            {
                "type": "text",
                "text": (
                    SELECT_INSTRUCTIONS.format(k=k)
                    + "\n"
                    + _interest_block(self.config.interests)
                ),
                "cache_control": {"type": "ephemeral"},
            }
        ]
        resp = await self.client.messages.create(
            model=self.config.pipeline.models.select,
            max_tokens=16384,
            system=system,
            messages=messages,
        )
        self.usage.add(resp.usage)
        data = _parse_json_response(resp.content[0].text, "{")

        id_to_scored = {s.paper.id: s for s in scored}
        chosen: list[ChosenPaper] = []
        for theme in data.get("themes", []):
            theme_name = theme.get("name", "Misc")
            for entry in theme.get("papers", []):
                pid = entry.get("id")
                s = id_to_scored.get(pid)
                if s is None:
                    continue
                chosen.append(
                    ChosenPaper(
                        paper=s.paper,
                        scores=s.scores,
                        theme=theme_name,
                        why_chosen=entry.get("why", ""),
                    )
                )
        print(
            f"  selected {len(chosen)} papers across "
            f"{len(data.get('themes', []))} themes"
        )
        return chosen

    async def _summarize_paper(
        self, paper: Paper, sem: asyncio.Semaphore
    ) -> str:
        async with sem:
            resp = await self.client.messages.create(
                model=self.config.pipeline.models.summarize,
                max_tokens=300,
                system=[
                    {
                        "type": "text",
                        "text": SUMMARIZE_INSTRUCTIONS,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Title: {paper.title}\n\n"
                            f"Abstract: {_truncate_abstract(paper.abstract)}"
                        ),
                    }
                ],
            )
            self.usage.add(resp.usage)
            return resp.content[0].text.strip()

    async def summarize(self, chosen: list[ChosenPaper]) -> list[ChosenPaper]:
        if not chosen:
            return chosen
        sem = asyncio.Semaphore(SUMMARY_CONCURRENCY)
        targets = [c for c in chosen if _has_summarizable_abstract(c.paper)]
        print(f"  summarizing {len(targets)}/{len(chosen)} items (skipping items without an abstract)...")
        tldrs = await asyncio.gather(
            *(self._summarize_paper(c.paper, sem) for c in targets)
        )
        for c, t in zip(targets, tldrs):
            c.tldr = t
        return chosen

    async def summarize_included(
        self, items: list[IncludedItem]
    ) -> list[IncludedItem]:
        if not items:
            return items
        sem = asyncio.Semaphore(SUMMARY_CONCURRENCY)
        targets = [i for i in items if _has_summarizable_abstract(i.paper)]
        print(f"  summarizing {len(targets)}/{len(items)} always-include items...")
        tldrs = await asyncio.gather(
            *(self._summarize_paper(i.paper, sem) for i in targets)
        )
        for i, t in zip(targets, tldrs):
            i.tldr = t
        return items
