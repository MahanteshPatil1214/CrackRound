"""Session-end memory work (Day 4): pick the store, save answers, weak topics.

``MEMORY=mock|sqlite`` in .env selects the backend behind MemoryProtocol
(mock is Dev A's in-memory store, sqlite is Dev B's SQLiteMemory - the
default, unchanged). Every write is best-effort: a memory failure is logged
and never crashes an interview that has already been conducted.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("agent.session_memory")


def build_memory() -> object:
    """Pick the store from MEMORY env ('sqlite' by default, or 'mock')."""
    chosen = os.getenv("MEMORY", "sqlite").strip().lower()
    if chosen == "mock":
        from .mock_memory import MockMemory

        return MockMemory()
    if chosen == "sqlite":
        from memory.sqlite_store import SQLiteMemory

        return SQLiteMemory()
    raise ValueError(f"Unknown MEMORY {chosen!r} (use 'mock' or 'sqlite')")


def _field(state: Any, key: str, default: Any = None) -> Any:
    """Read a state field from a dict (LangGraph) or an InterviewState model."""
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _supported_kwargs(func: Any, kwargs: dict) -> dict:
    """Keep only the keyword args the backend's signature accepts.

    MemoryProtocol's save_answer takes five positional args; backends may
    accept extras (topic, scores_json, question_id, difficulty, timestamp)
    or not. Extra kwargs are dropped instead of raising TypeError.
    """
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):  # builtins / C functions: pass nothing extra
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in parameters}


def save_session_answers(memory: Any, state: Any) -> int:
    """Save every evaluated turn of a finished session; return the count.

    Each record carries topic, question id, rubric scores, difficulty and a
    timestamp. Any memory error is logged and skipped - the interview result
    must never be lost because storage failed.
    """
    user_id = _field(state, "user_id", "")
    session_id = _field(state, "session_id", "")
    difficulty = _field(state, "current_difficulty") or _field(state, "difficulty", "")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    saved = 0
    for turn in _field(state, "history", []) or []:
        if turn.evaluation is None:
            continue  # empty/unevaluated answers are not answers we scored
        extra = {
            "topic": turn.topic,
            "scores_json": json.dumps(turn.evaluation.scores),
            "question_id": turn.question_id,
            "difficulty": difficulty,
            "timestamp": timestamp,
        }
        try:
            supported = _supported_kwargs(memory.save_answer, extra)
            memory.save_answer(
                user_id,
                session_id,
                turn.question,
                turn.answer,
                turn.evaluation.average(),
                **supported,
            )
            saved += 1
        except Exception as exc:  # noqa: BLE001 - never crash over storage
            logger.warning(
                "Could not save answer for topic %s (%s) - continuing",
                turn.topic,
                exc,
            )
    return saved


def session_weak_topics(state: Any, threshold: float) -> list[str]:
    """Topics whose average over this session's evaluated turns is below threshold."""
    totals: dict[str, list[float]] = {}
    for turn in _field(state, "history", []) or []:
        if turn.evaluation is not None:
            totals.setdefault(turn.topic, []).append(turn.evaluation.average())
    averages = {topic: sum(v) / len(v) for topic, v in totals.items()}
    return sorted(
        (topic for topic, avg in averages.items() if avg < threshold),
        key=lambda topic: averages[topic],
    )
