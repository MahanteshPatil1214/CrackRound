"""MockEvaluator: deterministic stand-in for Dev B's real evaluator (Day 1).

Implements EvaluatorProtocol so the full interview loop and the decide rules
can be exercised without any model call. Scores vary with answer length in a
documented, deterministic way so tests can force "low" and "high" outcomes.
"""
from __future__ import annotations

from .contracts import EvaluatorInput, EvaluatorOutput

CRITERIA: tuple[str, ...] = ("correctness", "depth", "examples", "clarity")


def base_score(word_count: int) -> int:
    """Map answer length to a base score (1..5).

    < 10 words -> 2 (average lands below 3, triggers follow-up),
    10..39 words -> 3, >= 40 words -> 4 (average >= 3, moves to next topic).
    """
    if word_count < 10:
        return 2
    if word_count < 40:
        return 3
    return 4


class MockEvaluator:
    """Fixed but valid EvaluatorOutput; scores jitter slightly per criterion.

    Each criterion gets ``base - 1 .. base + 1`` (clamped to 1..5), derived
    from the answer length, so averages stay on the correct side of 3 for
    clearly short vs. clearly long answers.
    """

    def evaluate(self, input: EvaluatorInput) -> EvaluatorOutput:
        """Score one answer deterministically from its length."""
        words = len(input.answer.split())
        base = base_score(words)
        scores: dict[str, int] = {}
        for index, criterion in enumerate(CRITERIA):
            jitter = (len(input.answer) + index) % 3
            scores[criterion] = min(5, max(1, base - 1 + jitter))
        snippet = " ".join(input.answer.split()[:12])
        return EvaluatorOutput(
            scores=scores,
            evidence_quotes=[snippet] if snippet else [],
            feedback=self._feedback(words, base),
            confidence=0.5,
            model_answer=(
                "Not provided by the mock evaluator; the real evaluator returns "
                "a model answer at the candidate's level."
            ),
        )

    @staticmethod
    def _feedback(words: int, base: int) -> str:
        """Honest, answer-specific mock feedback (never generic praise)."""
        if base <= 2:
            return (
                f"Mock feedback: only {words} words - the answer is too thin. "
                "An interviewer would push for the why and a concrete example."
            )
        if base == 3:
            return (
                f"Mock feedback: {words} words. The basics are present, but depth "
                "and a concrete example are missing."
            )
        return (
            f"Mock feedback: {words} words. Structured and specific, including an "
            "example; an interviewer would still push on trade-offs."
        )

