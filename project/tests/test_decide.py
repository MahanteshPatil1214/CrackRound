"""Decide node rules (Day 2): follow_up, next_topic, end - with reasons.

Thresholds come from the real config/interview.yaml via load_interview(),
so these tests also pin the shipped config values.
"""
from __future__ import annotations

import pytest

from agent.config_loader import load_interview
from agent.contracts import EvaluatorOutput
from agent.nodes.decide import make_decide_node
from agent.state import InterviewState, Turn

PLAN = ["topic_a", "topic_b", "topic_c"]
INTERVIEW = load_interview()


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
    scores: dict[str, int],
    *,
    main_turns: int = 1,
    follow_up_done: bool = False,
    current_topic: str = "topic_a",
    answer: str = "a sufficiently long answer about the topic",
) -> InterviewState:
    """State with ``main_turns`` evaluated main turns on ``current_topic``.

    The last turn carries the evaluation decide() inspects; optional earlier
    turns exist only to reach the main-question limit.
    """
    turns = [
        Turn(
            question=f"q{i}",
            answer=answer,
            topic=current_topic,
            evaluation=_evaluation(scores),
        )
        for i in range(main_turns)
    ]
    if follow_up_done:
        turns.append(
            Turn(
                question="follow-up",
                answer=answer,
                topic=current_topic,
                is_follow_up=True,
                evaluation=_evaluation(scores),
            )
        )
    return InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=PLAN,
        history=turns,
        current_topic=current_topic,
        turn_count=len(turns),
    )


def _decide():
    """The decide node built from the shipped interview config."""
    return make_decide_node(INTERVIEW)


def test_low_average_returns_follow_up() -> None:
    """Average below min_topic_score with no follow-up yet -> follow_up."""
    result = _decide()(_state({"correctness": 2, "depth": 2}))

    assert result["decision"] == "follow_up"
    assert result["next_action"] == "ask"
    assert "2.00" in result["decision_reason"]  # avg of 2,2 -> shown in reason


def test_strong_answer_probes_deeper() -> None:
    """Average >= 3 but correctness >= probe_min -> follow_up (probe)."""
    result = _decide()(_state({"correctness": 5, "depth": 3}))

    assert result["decision"] == "follow_up"
    assert "correctness 5" in result["decision_reason"]


def test_mid_answer_returns_next_topic() -> None:
    """Average >= 3 and correctness < probe_min -> next_topic."""
    result = _decide()(_state({"correctness": 3, "depth": 3}))

    assert result["decision"] == "next_topic"
    assert result["next_action"] == "ask"
    assert result["current_topic"] == "topic_b"


def test_no_second_follow_up_on_same_topic() -> None:
    """A follow-up already used on the topic -> next_topic even if weak."""
    result = _decide()(_state({"correctness": 1, "depth": 2}, follow_up_done=True))

    assert result["decision"] == "next_topic"
    assert result["current_topic"] == "topic_b"
    assert "already asked" in result["decision_reason"]


def test_end_after_max_main_questions() -> None:
    """Once max_main_questions main turns exist, decide ends regardless."""
    limit = INTERVIEW.max_main_questions
    result = _decide()(
        _state({"correctness": 2, "depth": 2}, main_turns=limit)
    )

    assert result["decision"] == "end"
    assert result["next_action"] == "end"
    assert str(limit) in result["decision_reason"]


def test_follow_ups_do_not_count_towards_the_limit() -> None:
    """max main turns plus a follow-up still ends (limit counts mains only)."""
    limit = INTERVIEW.max_main_questions
    result = _decide()(
        _state({"correctness": 2, "depth": 2}, main_turns=limit, follow_up_done=True)
    )

    assert result["decision"] == "end"


def test_end_when_plan_exhausted() -> None:
    """A mid score on the last planned topic ends the interview."""
    result = _decide()(
        _state({"correctness": 3, "depth": 3}, current_topic="topic_c")
    )

    assert result["decision"] == "end"
    assert "plan exhausted" in result["decision_reason"]


def test_candidate_typed_end() -> None:
    """end_requested ends immediately without touching the score rules."""
    state = _state({"correctness": 2, "depth": 2})
    state.end_requested = True

    result = _decide()(state)

    assert result["decision"] == "end"
    assert "end" in result["decision_reason"]


def test_empty_answer_never_follows_up() -> None:
    """An empty answer advances to the next topic, no follow-up."""
    result = _decide()(_state({"correctness": 1, "depth": 1}, answer="   "))

    assert result["decision"] == "next_topic"
    assert "empty" in result["decision_reason"]


@pytest.mark.parametrize(
    "answer",
    ["I don't know", "idk", "no idea", "Not sure"],
)
def test_unknown_answer_never_follows_up(answer: str) -> None:
    """A short 'I don't know' answer moves on without an aggressive probe."""
    result = _decide()(_state({"correctness": 1, "depth": 1}, answer=answer))

    assert result["decision"] == "next_topic"
    assert "don't know" in result["decision_reason"]


def test_unevaluated_turn_advances() -> None:
    """No evaluation (evaluator error) -> advance, interview continues."""
    state = _state({"correctness": 3, "depth": 3})
    state.history[-1].evaluation = None

    result = _decide()(state)

    assert result["decision"] == "next_topic"
    assert "no score" in result["decision_reason"]


def test_every_branch_records_a_reason() -> None:
    """Every decision carries a human-readable reason for --verbose."""
    states = [
        _state({"correctness": 2, "depth": 2}),
        _state({"correctness": 5, "depth": 5}),
        _state({"correctness": 3, "depth": 3}),
        _state({"correctness": 3, "depth": 3}, current_topic="topic_c"),
    ]
    for state in states:
        result = _decide()(state)
        assert result["decision_reason"].strip()
        assert result["decision"] in {"follow_up", "next_topic", "end"}
        assert result["next_action"] in {"ask", "end"}
