"""Session transcripts (Day 6): save what happened as JSON for quality review.

Every finished session is written to logs/transcripts/ (gitignored) as one
JSON file: session metadata, the plan, the difficulty path, the exact
messages the candidate saw, and every turn with its rubric scores. Saving is
best-effort - a transcript failure is logged and never breaks an interview
that has already been conducted.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("agent.transcript")

# project/logs/transcripts - resolved from this file, not the cwd.
TRANSCRIPT_DIR = Path(__file__).resolve().parent.parent / "logs" / "transcripts"


def _value(state: Any, key: str, default: Any = None) -> Any:
    """Read a state field from a dict (LangGraph) or an InterviewState model."""
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _turn_dict(index: int, turn: Any) -> dict:
    """One history turn as plain JSON; scores are None when not evaluated."""
    evaluation = turn.evaluation
    return {
        "n": index,
        "question": turn.question,
        "answer": turn.answer,
        "topic": turn.topic,
        "is_follow_up": turn.is_follow_up,
        "question_id": turn.question_id,
        "scores": dict(evaluation.scores) if evaluation is not None else None,
        "score": round(evaluation.average(), 2) if evaluation is not None else None,
        "feedback": evaluation.feedback if evaluation is not None else None,
    }


def build_transcript(state: Any, messages: list[dict] | None = None) -> dict:
    """Plain-JSON view of a finished session for logs/transcripts/.

    ``messages`` are the interviewer lines the candidate actually saw
    (questions, hints, neutral lines), collected by the runner; without them
    the turns still carry every question and answer.
    """
    history = _value(state, "history", []) or []
    changes = _value(state, "difficulty_history", []) or []
    plan = _value(state, "interview_plan")
    return {
        "session_id": _value(state, "session_id", ""),
        "user_id": _value(state, "user_id", ""),
        "role": _value(state, "role", ""),
        "level": _value(state, "level", ""),
        "difficulty_chosen": _value(state, "difficulty", ""),
        "completed": bool(_value(state, "completed", False)),
        "decision_reason": _value(state, "decision_reason", ""),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plan": list(plan.topics()) if plan is not None else list(
            _value(state, "plan", []) or []
        ),
        "difficulty_path": [_value(state, "difficulty", "")]
        + [change.new for change in changes],
        "hints_total": _value(state, "hints_total", 0),
        "weak_topics": list(_value(state, "weak_topics", []) or []),
        "carried_weak_topics": list(_value(state, "carried_weak_topics", []) or []),
        "messages": list(messages or []),
        "turns": [_turn_dict(index, turn) for index, turn in enumerate(history, 1)],
    }


def save_transcript(
    state: Any,
    messages: list[dict] | None = None,
    directory: Path | None = None,
) -> Path | None:
    """Write one session transcript; return its path (None on failure).

    Never raises: a finished interview must not be lost over a file error.
    """
    try:
        target = directory or TRANSCRIPT_DIR
        target.mkdir(parents=True, exist_ok=True)
        session_id = str(_value(state, "session_id", "") or "session")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        path = target / f"{session_id}_{stamp}.json"
        path.write_text(
            json.dumps(build_transcript(state, messages), indent=2,
                       ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path
    except Exception as exc:  # noqa: BLE001 - transcripts are best-effort
        logger.warning("Could not save transcript (%s) - continuing", exc)
        return None
