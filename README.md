# paper_feed

Add lesswrong and alignment forum and maybe some others

Check why giving me older stuff


Personal weekly research-paper digest. Each run produces a markdown file in `digests/` with:

- **25 papers** from the last week, grouped into themes, with TL;DRs
- **10 papers** from the past ~90 days that became newly relevant this week
  (citation velocity + co-cited by new hot papers)

Tailored to my interests via `config.yaml` (free-form description + a list of
papers I liked as few-shot positive examples).

## Setup

```bash
uv sync
cp .env.example .env  # add ANTHROPIC_API_KEY
```

Edit `config.yaml`: fill in `interests.description` and `interests.liked_papers`.

## Run

```bash
uv run paper-feed --dry-run     # sanity-check config + state
uv run paper-feed                # full run; writes digests/YYYY-MM-DD.md
```

Then `git add digests/ state/ && git commit -m "..."` to keep the history.

## Sources

Configured in `config.yaml`:

- arXiv (categories + lookback window)
- Semantic Scholar (recent + citation snapshots for the resurface logic)
- Hugging Face Daily Papers (community votes captured as a ranking signal)
- OpenReview (ICLR/NeurIPS submissions — pre-arxiv signal)
- Generic RSS (lab blogs, etc.)

## How it works

1. Fetch in parallel from every enabled source.
2. Dedup on `arxiv_id` (fall back to fuzzy title); merge per-source signals.
3. Drop already-shown papers (`state/seen.json`).
4. Three-pass Claude rank: score-all (Haiku) → holistic select-25 (Sonnet) →
   parallel TL;DRs (Haiku). All passes prompt-cache the interest profile.
5. Snapshot Semantic Scholar citation counts for everything in the past-90d
   pool.
6. Compute resurface score = velocity + co-citation boost from this week's
   top 25, scaled by original relevance. Pick top 10.
7. Render markdown, update state.

State files (`state/`) are committed alongside digests so history is
reproducible across machines.
