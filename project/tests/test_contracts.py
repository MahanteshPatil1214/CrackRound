"""Evaluator contract validation: the shared types Dev B codes against."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.contracts import EvaluatorOutput


def _output(scores: dict[str, int]) -> EvaluatorOutput:
    return EvaluatorOutput(
        scores=scores,
        evidence_quotes=[],
        feedback="fb",
        confidence=0.4,
        model_answer="ma",
    )


def test_average_of_scores() -> None:
    """average() returns the mean across criteria."""
    assert _output({"a": 1, "b": 5}).average() == pytest.approx(3.0)


def test_rejects_scores_outside_1_to_5() -> None:
    """A score of 0 or 6 fails validation - Dev B's output must stay in range."""
    with pytest.raises(ValidationError):
        _output({"a": 0, "b": 3})
    with pytest.raises(ValidationError):
        _output({"a": 6})


def test_rejects_empty_scores() -> None:
    """An empty score dict is invalid."""
    with pytest.raises(ValidationError):
        _output({})


def test_rejects_confidence_outside_0_to_1() -> None:
    """Confidence must be a probability."""
    with pytest.raises(ValidationError):
        EvaluatorOutput(
            scores={"a": 3},
            evidence_quotes=[],
            feedback="fb",
            confidence=1.5,
            model_answer="ma",
        )
