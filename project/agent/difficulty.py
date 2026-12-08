"""Rule-based difficulty controller (Day 4): step up, hold, step down.

The controller is deterministic code, never an LLM: it averages the most
recent answer scores (each answer's score is the mean of its rubric scores)
and compares them with the thresholds in config/interview.yaml. Guardrails
(one step at a time, floor/ceiling, original-difficulty limit, cooldown)
are applied after the rules, so the difficulty can only move inside a safe
band. Every decision carries a one-line ``reason`` for --verbose.
"""
from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field

DifficultyLevel = Literal["easy", "medium", "hard"]
DifficultyAction = Literal["step_up", "hold", "step_down"]

# easy < medium < hard: the order every step/guard rule works in.
RANK: dict[str, int] = {"easy": 0, "medium": 1, "hard": 2}
NAME: dict[int, str] = {rank: name for name, rank in RANK.items()}


class DifficultyDecision(BaseModel):
    """One controller verdict for the answer that was just evaluated."""

    decision: DifficultyAction = Field(
        description="step_up / hold / step_down (rule verdict after guardrails)"
    )
    new_difficulty: DifficultyLevel = Field(
        description="Difficulty to ask the next question at (== current on hold)"
    )
    hint_flag: bool = Field(
        default=False,
        description="True when the candidate is struggling and deserves a hint",
    )
    reason: str = Field(min_length=1, description="One line explaining the verdict")


def adapt_difficulty(
    recent_scores: Sequence[float],
    current: DifficultyLevel,
    original: DifficultyLevel,
    level: str,
    turns_since_change: int | None,
) -> DifficultyDecision:
    """Decide the next difficulty from the recent answer scores.

    Parameters
    ----------
    recent_scores
        Per-answer scores (mean of that answer's rubric scores), oldest first.
    current
        Difficulty in use right now.
    original
        Difficulty the candidate chose for this session (the guardrail anchor).
    level
        Candidate level (fresher/junior/mid). The rules are level-independent:
        difficulty only moves inside the level band.
    turns_since_change
        Turns since the last difficulty change, or None when there has been
        no change yet (no cooldown applies).
    """
    # Day 4 step 2: skeleton only - the rules arrive in step 3.
    return DifficultyDecision(
        decision="hold",
        new_difficulty=current,
        hint_flag=False,
        reason="difficulty controller skeleton - rules not implemented yet",
    )
