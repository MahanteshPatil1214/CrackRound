"""Decide node rules: follow_up on low scores, next_topic on high, end at the limit."""
from __future__ import annotations

import pytest

from agent.contracts import EvaluatorOutput
from agent.nodes.decide import make_decide_node
from agent.state import InterviewState, Turn

PLAN = ["topic_a", "topic_b", "topic_c"]


def _evaluation(scores: dict[str, int]) -> EvaluatorOutput:
    """Build a valid evaluation with the given criterion scores."""
    return EvaluatorOutput(
        scores=scores,
        evidence_quotes=["quote"],
        feedback="specific feedback",
        confidence=0.5,
        model_answer="model answer",
    )


def _state(
    average_scores: dict[str, int],
    *,
    turn_count: int = 1,
    follow_up_done: bool = False,
    current_topic: str = "topic_a",
) -> InterviewState:
    """State with one evaluated turn on ``current_topic``."""
    turns = [
        Turn(question="q1", answer="a1", topic=current_topic, evaluation=_evaluation(average_scores))
    ]
    if follow_up_done:
        turns.append(
            Turn(
                question="q2",
                answer="a2",
                topic=current_topic,
                is_follow_up=True,
                evaluation=_evaluation(average_scores),
            )
        )
    return InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=PLAN,
        history=turns,
        current_topic=current_topic,
        turn_count=turn_count,
    )


def test_low_average_returns_follow_up() -> None:
    """Average below 3 with no follow-up yet -> follow_up on the same topic."""
    decide = make_decide_node(max_questions=5, pass_score=3.0)
    state = _state({"correctness": 2, "depth": 2})

    result = decide(state)

    assert result == {"decision": "follow_up", "next_action": "ask"}


def test_high_average_returns_next_topic() -> None:
    """Average at or above 3 -> next_topic, advancing the plan."""
    decide = make_decide_node(max_questions=5, pass_score=3.0)
    state = _state({"correctness": 4, "depth": 4})

    result = decide(state)

    assert result["decision"] == "next_topic"
    assert result["next_action"] == "ask"
    assert result["current_topic"] == "topic_b"


def test_no_second_follow_up_on_same_topic() -> None:
    """A low score after a follow-up already used -> next_topic, not follow_up."""
    decide = make_decide_node(max_questions=5, pass_score=3.0)
    state = _state({"correctness": 1, "depth": 2}, follow_up_done=True)

    result = decide(state)

    assert result["decision"] == "next_topic"
    assert result["current_topic"] == "topic_b"


def test_end_after_max_questions() -> None:
    """Once 5 questions were asked, decide ends regardless of score."""
    decide = make_decide_node(max_questions=5, pass_score=3.0)
    state = _state({"correctness": 2, "depth": 2}, turn_count=5)

    result = decide(state)

    assert result == {"decision": "end", "next_action": "end"}


def test_end_when_plan_exhausted() -> None:
    """A high score on the last planned topic ends the interview."""
    decide = make_decide_node(max_questions=5, pass_score=3.0)
    state = _state({"correctness": 5, "depth": 5}, current_topic="topic_c")

    result = decide(state)

    assert result == {"decision": "end", "next_action": "end"}


@pytest.mark.parametrize("scores", [{"a": 2, "b": 2}, {"a": 5, "b": 5}])
def test_decide_returns_a_valid_action(scores: dict[str, int]) -> None:
    """Any decision is one of the three contract actions with a valid router target."""
    decide = make_decide_node(max_questions=5, pass_score=3.0)
    result = decide(_state(scores))
    assert result["decision"] in {"follow_up", "next_topic", "end"}
    assert result["next_action"] in {"ask", "end"}
