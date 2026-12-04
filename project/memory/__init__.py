"""Storage layer behind a simple interface (Dev B owns this).

Interface defines what the agent core needs from memory. Storage can be
swapped (SQLite now, Postgres later) without touching the agent core.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class MemoryProtocol(Protocol):
    """What the agent core needs from memory.

    Any storage backend (SQLite, Postgres, etc.) must implement these
    methods. Use ``isinstance(store, MemoryProtocol)`` to verify at
    runtime.
    """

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

    def get_history(self, user_id: str, session_id: str) -> list[dict]:
        """Return all answers for a user session, ordered by time.

        Each dict contains at minimum: question, answer, score, topic.
        """
        ...
