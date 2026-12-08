"""Adapt node: run the difficulty controller after every evaluated answer (Day 4).

Sits between ``evaluate`` and ``decide``. It feeds the last answer scores
(each answer's score is the mean of its rubric scores) to the rule-based
controller in agent/difficulty.py and records the verdict in the state:

- an applied change updates ``current_difficulty``, appends to
  ``difficulty_history`` and resets ``turns_since_change``;
- a change is never applied in the middle of a follow-up chain: when the
  turn just answered was a follow-up, the decision is deferred and takes
  effect at the next main question;
- every call leaves a one-line ``adapt_decision`` for --verbose.
"""
from __future__ import annotations

from typing import Callable

from ..config_loader import InterviewConfig
from ..difficulty import DifficultyChange, adapt_difficulty
from ..state import InterviewState


def _plan_target(state: InterviewState) -> str | None:
    """Difficulty the current plan item asks at (None for states without a plan)."""
    if state.interview_plan is None:
        return None
    item = state.interview_plan.item_for(state.current_topic)
    return item.target_difficulty if item else None


def make_adapt_node(
    interview: InterviewConfig,
) -> Callable[[InterviewState], dict]:
    """Build the adapt node around one interview config."""

    def adapt(state: InterviewState) -> dict:
        """Judge the answer just evaluated and move the difficulty if allowed."""
        if state.end_requested:
            return {}  # candidate typed 'end' - nothing to adapt

        updates: dict = {"turns_since_change": state.turns_since_change + 1}

        last = state.history[-1] if state.history else None
        if last is None or last.evaluation is None:
            updates["adapt_decision"] = "hold: no evaluated answer on this turn"
            updates["hint_flag"] = False
            return updates
        if last.is_follow_up:
            updates["adapt_decision"] = (
                "hold: follow-up chain in progress - change deferred to the "
                "next main question"
            )
            updates["hint_flag"] = False
            return updates

        current = state.current_difficulty or _plan_target(state) or state.difficulty
        recent = [
            turn.evaluation.average()
            for turn in state.history
            if turn.evaluation is not None
        ]
        # None = no change has happened yet, so no cooldown applies.
        turns = None if not state.difficulty_history else state.turns_since_change + 1
        decision = adapt_difficulty(
            recent,
            current,  # type: ignore[arg-type]
            state.difficulty,  # type: ignore[arg-type]
            state.level,
            turns,
            config=interview.difficulty,
        )
        updates["adapt_decision"] = f"{decision.decision}: {decision.reason}"
        updates["hint_flag"] = decision.hint_flag
        if decision.decision != "hold":
            updates["current_difficulty"] = decision.new_difficulty
            updates["turns_since_change"] = 0
            updates["difficulty_history"] = [
                *state.difficulty_history,
                DifficultyChange(
                    turn=state.turn_count,
                    old=current,  # type: ignore[arg-type]
                    new=decision.new_difficulty,
                    reason=decision.reason,
                ),
            ]
        return updates

    return adapt
