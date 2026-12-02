"""Evaluator contracts shared by the Interviewer (Dev A) and the Evaluator (Dev B).

Dev B implements the real evaluator against these types; the graph only ever
depends on ``EvaluatorProtocol``, so swapping evaluators needs no graph change.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator


class EvaluatorInput(BaseModel):
    """Everything the evaluator needs to score a single answer."""

    question: str = Field(description="The question that was asked")
    answer: str = Field(description="The candidate's answer")
    rubric_type: str = Field(description="Which rubric to score against")
    level: str = Field(description="Candidate level, e.g. fresher/junior/mid")


class EvaluatorOutput(BaseModel):
    """Strict, machine-readable result of scoring one answer."""

    scores: dict[str, int] = Field(description="criterion name -> score in 1..5")
    evidence_quotes: list[str] = Field(
        default_factory=list, description="Verbatim quotes from the answer"
    )
    feedback: str = Field(description="Specific, honest feedback")
    confidence: float = Field(ge=0.0, le=1.0, description="Evaluator confidence 0..1")
    model_answer: str = Field(description="Model answer at the candidate's level")

    @field_validator("scores")
    @classmethod
    def _scores_must_be_non_empty_1_to_5(cls, value: dict[str, int]) -> dict[str, int]:
        """Reject empty score dicts and any score outside 1..5."""
        if not value:
            raise ValueError("scores must not be empty")
        bad = {k: s for k, s in value.items() if not 1 <= s <= 5}
        if bad:
            raise ValueError(f"scores must be integers in 1..5, got {bad}")
        return value

    def average(self) -> float:
        """Return the mean score across criteria (1.0..5.0)."""
        return sum(self.scores.values()) / len(self.scores)


@runtime_checkable
class EvaluatorProtocol(Protocol):
    """Structural interface that any evaluator (mock or real) must satisfy."""

    def evaluate(self, input: EvaluatorInput) -> EvaluatorOutput:
        """Score one answer against the rubric for its question type."""
        ...
