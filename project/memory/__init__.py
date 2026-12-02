"""Storage layer behind a simple interface (Dev B owns this; memory lands Day 4).

Interface stub only - no logic today, so storage can be swapped (SQLite now,
Postgres later) without touching the agent core.
"""
from __future__ import annotations

from typing import Protocol


class MemoryProtocol(Protocol):
    """What the agent core needs from memory."""

    def save_answer(
        self,
        user_id: str,
        session_id: str,
        question: str,
        answer: str,
        score: float,
    ) -> None:
        """Persist one answered turn for a user session."""
        ...

    def get_weak_topics(self, user_id: str) -> list[str]:
        """Return topics this user has historically scored poorly on."""
        ...
