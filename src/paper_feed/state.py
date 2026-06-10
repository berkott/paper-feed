from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from paper_feed.models import Paper


class PoolEntry(BaseModel):
    paper: Paper
    first_seen: datetime
    relevance_score: int


class State(BaseModel):
    pool: dict[str, PoolEntry] = Field(default_factory=dict)
    # ss_paper_id -> list of (iso_week_str, citation_count). Rolling 13-week window.
    citations: dict[str, list[tuple[str, int]]] = Field(default_factory=dict)
    seen: list[str] = Field(default_factory=list)


def load(state_dir: Path) -> State:
    pool: dict[str, PoolEntry] = {}
    citations: dict[str, list[tuple[str, int]]] = {}
    seen: list[str] = []

    if (p := state_dir / "pool.json").exists():
        raw = json.loads(p.read_text())
        pool = {k: PoolEntry.model_validate(v) for k, v in raw.items()}
    if (p := state_dir / "citations.json").exists():
        raw = json.loads(p.read_text())
        citations = {k: [tuple(item) for item in v] for k, v in raw.items()}
    if (p := state_dir / "seen.json").exists():
        seen = json.loads(p.read_text())

    return State(pool=pool, citations=citations, seen=seen)


def save(state_dir: Path, state: State) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "pool.json").write_text(
        json.dumps(
            {k: v.model_dump(mode="json") for k, v in state.pool.items()},
            indent=2,
        )
    )
    (state_dir / "citations.json").write_text(json.dumps(state.citations, indent=2))
    (state_dir / "seen.json").write_text(json.dumps(state.seen, indent=2))
