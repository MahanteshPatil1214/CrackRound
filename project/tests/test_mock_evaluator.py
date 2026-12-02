"""MockEvaluator: valid outputs, length-based scores, deterministic behaviour."""
from __future__ import annotations

import pytest

from agent.contracts import EvaluatorInput, EvaluatorProtocol
from agent.mock_evaluator import MockEvaluator

LONG_ANSWER = " ".join(["word"] * 80)


def _input(answer: str) -> EvaluatorInput:
    return EvaluatorInput(
        question="What is an index?",
        answer=answer,
        rubric_type="technical_concept",
        level="junior",
    )


def test_satisfies_the_evaluator_protocol() -> None:
    """The mock is a drop-in for EvaluatorProtocol (same shape as Dev B's real one)."""
    assert isinstance(MockEvaluator(), EvaluatorProtocol)


def test_output_is_valid() -> None:
    """Scores are 1..5, confidence 0..1, feedback and model answer present."""
    output = MockEvaluator().evaluate(_input("An index speeds up reads with a btree."))

    assert output.scores and all(1 <= v <= 5 for v in output.scores.values())
    assert 0.0 <= output.confidence <= 1.0
    assert output.feedback
    assert output.model_answer
    assert output.evidence_quotes  # quotes the candidate's own words


def test_short_answer_scores_low_and_long_answer_scores_high() -> None:
    """Length drives the average: short < 3 <= long, so decide can be exercised."""
    evaluator = MockEvaluator()
    short = evaluator.evaluate(_input("it works")).average()
    long = evaluator.evaluate(_input(LONG_ANSWER)).average()

    assert short < 3.0
    assert long >= 3.0


def test_deterministic_for_the_same_answer() -> None:
    """Same input twice -> identical output (tests may rely on exact scores)."""
    evaluator = MockEvaluator()

    assert evaluator.evaluate(_input("same answer")) == evaluator.evaluate(
        _input("same answer")
    )


def test_average_matches_scores() -> None:
    """average() is the plain mean of the criterion scores."""
    output = MockEvaluator().evaluate(_input(LONG_ANSWER))

    assert output.average() == pytest.approx(sum(output.scores.values()) / len(output.scores))
