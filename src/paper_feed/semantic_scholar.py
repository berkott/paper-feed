"""Semantic Scholar API client. Used for citation snapshots + reference graphs."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

BASE = "https://api.semanticscholar.org/graph/v1"
BATCH_LIMIT = 500
RATE_DELAY_NO_KEY = 1.1
RATE_DELAY_WITH_KEY = 0.12


class SemanticScholarClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        self.delay = RATE_DELAY_WITH_KEY if self.api_key else RATE_DELAY_NO_KEY
        self._client = httpx.AsyncClient(
            timeout=60.0,
            headers={"x-api-key": self.api_key} if self.api_key else {},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "SemanticScholarClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def _post(self, path: str, params: dict, body: dict) -> Any:
        for attempt in range(5):
            resp = await self._client.post(f"{BASE}{path}", params=params, json=body)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 503):
                wait = self.delay * (2**attempt)
                print(f"  ss: {resp.status_code}, retrying in {wait:.1f}s")
                await asyncio.sleep(wait)
                continue
            resp.raise_for_status()
        resp.raise_for_status()

    async def batch_papers(
        self, ids: list[str], fields: str
    ) -> list[dict | None]:
        """Batch-look-up papers. `ids` are SS-format strings like 'arxiv:2401.12345'.

        Returns a list aligned with input order; entries are None if not found.
        """
        if not ids:
            return []
        out: list[dict | None] = []
        for i in range(0, len(ids), BATCH_LIMIT):
            chunk = ids[i : i + BATCH_LIMIT]
            data = await self._post(
                "/paper/batch", params={"fields": fields}, body={"ids": chunk}
            )
            out.extend(data or [])
            if i + BATCH_LIMIT < len(ids):
                await asyncio.sleep(self.delay)
        return out
