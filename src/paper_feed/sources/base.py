from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from paper_feed.models import Paper


class Source(ABC):
    name: str

    @abstractmethod
    async def fetch(self, since: datetime) -> list[Paper]:
        """Return all papers published from `since` to now."""
