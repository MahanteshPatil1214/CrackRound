"""Decide node: follow_up, next_topic or end after each answer."""
from __future__ import annotations

from typing import Callable

from ..state import InterviewState


def _advance(state: InterviewState) -> dict:
    """Move to the next planned topic, or end if the plan is exhausted."""
    try:
        index = state.plan.index(state.current_topic)
    except ValueError:
        index = -1
    if index + 1 >= len(state.plan):
        return {"decision": "end", "next_action": "end"}
    return {
        "decision": "next_topic",
        "next_action": "ask",
        "current_topic": state.plan[index + 1],
    }


def make_decide_node(
    max_questions: int, pass_score: float
) -> Callable[[InterviewState], dict]:
    """Build the decide node with interview limits from config/levels.yaml."""

    def decide(state: InterviewState) -> dict:
        """Day-1 rules: end after max_questions; one follow-up per topic when
        the average score is below pass_score; otherwise next topic."""
        if state.turn_count >= max_questions:
            return {"decision": "end", "next_action": "end"}
        if not state.history or state.history[-1].evaluation is None:
            return _advance(state)
        average = state.history[-1].evaluation.average()
        follow_up_done = any(
            turn.topic == state.current_topic and turn.is_follow_up
            for turn in state.history
        )
        if average < pass_score and not follow_up_done:
            return {"decision": "follow_up", "next_action": "ask"}
        return _advance(state)

    return decide
