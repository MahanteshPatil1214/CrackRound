"""Evaluate node: truncation, empty-answer skip, evaluator failure (Tasks 5/6)."""
from __future__ import annotations

import logging

from agent.config_loader import load_interview
from agent.contracts import EvaluatorInput, EvaluatorOutput
from agent.nodes.evaluate import make_evaluate_node, topic_scores
from agent.state import InterviewState, Turn

INTERVIEW = load_interview()


class RecordingEvaluator:
    """Valid fixed output; records every EvaluatorInput it receives."""

    def __init__(self) -> None:
        self.inputs: list[EvaluatorInput] = []

    def evaluate(self, input: EvaluatorInput) -> EvaluatorOutput:
        self.inputs.append(input)
        return EvaluatorOutput(
            scores={"correctness": 4, "depth": 4, "examples": 4, "clarity": 4},
            evidence_quotes=["quoted"],
            feedback="solid answer",
            confidence=0.9,
            model_answer="model answer",
        )


class FailingEvaluator:
    """Raises on every call, like a real evaluator after its retries fail."""

    def evaluate(self, input: EvaluatorInput) -> EvaluatorOutput:
        raise RuntimeError("transport error: rate limited")


def _state(answer: str, *, evaluation: EvaluatorOutput | None = None) -> InterviewState:
    """State with one unevaluated (or evaluated) turn ready for scoring."""
    return InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=["topic_a"],
        current_topic="topic_a",
        history=[Turn(question="q1", answer=answer, topic="topic_a",
                      evaluation=evaluation)],
    )


def test_empty_answer_skips_evaluator() -> None:
    """An empty answer is never sent to the evaluator; turn stays unscored."""
    ev = RecordingEvaluator()
    node = make_evaluate_node(ev, INTERVIEW)

    result = node(_state("   "))

    assert result == {}
    assert ev.inputs == []


def test_long_answer_is_truncated_before_evaluator() -> None:
    """Answers above max_chars_for_evaluator are cut before the LLM sees them."""
    ev = RecordingEvaluator()
    node = make_evaluate_node(ev, INTERVIEW)
    huge = "x" * (INTERVIEW.answers.max_chars_for_evaluator + 500)

    node(_state(huge))

    assert len(ev.inputs) == 1
    assert len(ev.inputs[0].answer) <= INTERVIEW.answers.max_chars_for_evaluator
    assert ev.inputs[0].answer.endswith("...")


def test_evaluator_error_is_logged_and_swallowed(
    caplog,
) -> None:
    """A failing evaluator leaves the turn unevaluated instead of crashing."""
    node = make_evaluate_node(FailingEvaluator(), INTERVIEW)

    with caplog.at_level(logging.WARNING, logger="agent.nodes.evaluate"):
        result = node(_state("a perfectly fine answer to score"))

    assert result == {}  # no history change, no exception
    assert "Evaluator failed" in caplog.text


def test_successful_evaluation_updates_history_and_scores() -> None:
    """A scored turn lands in history with per-topic scores and weak topics."""
    node = make_evaluate_node(RecordingEvaluator(), INTERVIEW)

    result = node(_state("a perfectly fine answer to score"))

    assert result["history"][0].evaluation is not None
    assert result["scores"] == {"topic_a": 4.0}
    assert result["weak_topics"] == []  # 4.0 is above the pass score


def test_end_requested_short_circuits() -> None:
    """After 'end' the node does nothing even though history looks scorable."""
    ev = RecordingEvaluator()
    node = make_evaluate_node(ev, INTERVIEW)
    state = _state("answer")
    state.end_requested = True

    assert node(state) == {}
    assert ev.inputs == []


def test_topic_scores_averages_only_evaluated_turns() -> None:
    """Unevaluated turns are ignored; evaluated ones average per topic."""
    scored = EvaluatorOutput(
        scores={"correctness": 2, "depth": 2, "examples": 2, "clarity": 2},
        evidence_quotes=[], feedback="f", confidence=0.5, model_answer="m",
    )
    history = [
        Turn(question="q1", answer="a1", topic="t1", evaluation=scored),
        Turn(question="q2", answer="a2", topic="t1"),          # unevaluated
        Turn(question="q3", answer="a3", topic="t2", evaluation=scored),
    ]

    assert topic_scores(history) == {"t1": 2.0, "t2": 2.0}
