"""MockMemory: an in-memory store behind MemoryProtocol (Day 4).

Selected with ``MEMORY=mock`` in .env. The record list lives on the CLASS, so
two MockMemory() instances in one process share the same data - that is what
lets a scripted "second session" see the weak topics saved by the first.
Dev B's SQLiteMemory stays the default (``MEMORY=sqlite``).
"""
from __future__ import annotations

import json
import time
from typing import ClassVar

from memory.sqlite_store import WEAK_TOPIC_THRESHOLD

# Shared across instances: sessions in the same process must chain.
_RECORDS: ClassVar[list[dict]] = []
_SESSIONS: ClassVar[dict[str, dict]] = {}


class MockMemory:
    """In-memory dict/list implementation of MemoryProtocol."""

    def __init__(self) -> None:
        """Nothing to open; the store is process-wide and shared."""

    @classmethod
    def clear(cls) -> None:
        """Drop every stored record (tests use this to isolate runs)."""
        _RECORDS.clear()
        _SESSIONS.clear()

    # --- MemoryProtocol ---

    def save_answer(
        self,
        user_id: str,
        session_id: str,
        question: str,
        answer: str,
        score: float,
        *,
        topic: str = "",
        scores_json: str = "{}",
        question_id: str = "",
        difficulty: str = "",
        timestamp: float | str = "",
    ) -> None:
        """Persist one answered turn for a user session."""
        _RECORDS.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "question": question,
                "answer": answer,
                "score": float(score),
                "topic": topic,
                "scores": json.loads(scores_json or "{}"),
                "question_id": question_id,
                "difficulty": difficulty,
                "timestamp": timestamp or time.time(),
            }
        )

    def get_weak_topics(
        self, user_id: str, threshold: float = WEAK_TOPIC_THRESHOLD
    ) -> list[str]:
        """Topics whose average score for this user is below the threshold."""
        totals: dict[str, list[float]] = {}
        for record in _RECORDS:
            if record["user_id"] == user_id and record["topic"]:
                totals.setdefault(record["topic"], []).append(record["score"])
        averages = {
            topic: sum(values) / len(values) for topic, values in totals.items()
        }
        return sorted(
            (topic for topic, avg in averages.items() if avg < threshold),
            key=lambda topic: averages[topic],
        )

    def get_history(self, user_id: str, session_id: str) -> list[dict]:
        """All answers for one user session, in save order."""
        return [
            dict(record)
            for record in _RECORDS
            if record["user_id"] == user_id and record["session_id"] == session_id
        ]

    # --- extras the runner/evaluator may call (harmless no-ops) ---

    def create_session(
        self,
        session_id: str,
        user_id: str,
        role: str = "",
        level: str = "",
        difficulty: str = "",
    ) -> None:
        """Register a session (kept only for parity with SQLiteMemory)."""
        _SESSIONS[session_id] = {
            "user_id": user_id,
            "role": role,
            "level": level,
            "difficulty": difficulty,
        }

    def complete_session(self, session_id: str) -> None:
        """Mark a session completed (parity with SQLiteMemory)."""
        if session_id in _SESSIONS:
            _SESSIONS[session_id]["completed"] = True

    def log_llm_call(self, *args: object, **kwargs: object) -> None:
        """No token/cost logging in the mock store (evaluator calls stay safe)."""

    def get_session_cost(self, session_id: str) -> dict:
        """Zeroed cost summary so the runner's cost print is a no-op."""
        return {
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cost": 0.0,
            "call_count": 0,
        }
