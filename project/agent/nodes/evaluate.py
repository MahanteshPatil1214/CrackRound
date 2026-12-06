"""Evaluate node: score the last answer through the configured evaluator (Day 2).

Robustness rules:
- empty answers are not sent to the evaluator (nothing to score);
- answers are truncated to config/interview.yaml's max_chars_for_evaluator;
- any evaluator failure is logged and the turn is left unevaluated, so the
  interview continues instead of crashing (decide() then just advances).
"""
from __future__ import annotations

import logging
from typing import Callable

from ..contracts import EvaluatorInput, EvaluatorProtocol
from ..config_loader import InterviewConfig
from ..mock_evaluator import MockEvaluator
from ..state import InterviewState, Turn
from ..text_utils import truncate

logger = logging.getLogger("agent.nodes.evaluate")

# Day 1: every planned question is technical. Day 3 picks the rubric per question.
DEFAULT_RUBRIC_TYPE = "technical_concept"


def load_evaluator(name: str | None = None, memory: object | None = None) -> EvaluatorProtocol:
    """Pick the evaluator from EVALUATOR env ('mock' or 'real').

    Dev B's real evaluator plugs in as ``agent/real_evaluator.py`` exposing a
    ``RealEvaluator`` class - the graph never changes.

    When ``memory`` is provided (a store with ``log_llm_call``), it is passed
    to the real evaluator for per-call token logging. ``session_id`` is set
    per-turn by the evaluate node (it comes from runtime state, not config).
    """
    import os

    chosen = (name or os.getenv("EVALUATOR", "mock")).lower()
    if chosen == "mock":
        return MockEvaluator()
    if chosen == "real":
        try:
            from ..real_evaluator import RealEvaluator  # Dev B's file
        except ImportError as exc:
            raise RuntimeError(
                "EVALUATOR=real but agent/real_evaluator.py does not exist"
            ) from exc
        return RealEvaluator(memory=memory)
    raise ValueError(f"Unknown EVALUATOR {chosen!r} (use 'mock' or 'real')")


def topic_scores(history: list[Turn]) -> dict[str, float]:
    """Running average score (1.0..5.0) per topic across evaluated turns."""
    totals: dict[str, list[float]] = {}
    for turn in history:
        if turn.evaluation is not None:
            totals.setdefault(turn.topic, []).append(turn.evaluation.average())
    return {topic: sum(vals) / len(vals) for topic, vals in totals.items()}


def make_evaluate_node(
    evaluator: EvaluatorProtocol, interview: InterviewConfig
) -> Callable[[InterviewState], dict]:
    """Build the evaluate node around one interview config and evaluator."""

    def evaluate(state: InterviewState) -> dict:
        """Score the latest turn; skip cleanly on empty/failed evaluation."""
        if state.end_requested:
            return {}  # candidate typed 'end' - nothing to score
        if not state.history or state.history[-1].evaluation is not None:
            raise RuntimeError("evaluate node needs one unanswered turn in history")
        last = state.history[-1]
        if not last.answer.strip():
            logger.info("Empty answer on turn %d - skipping evaluation", len(state.history))
            return {}
        answer = truncate(last.answer, interview.answers.max_chars_for_evaluator)
        # Set session_id for token logging (RealEvaluator only; harmless no-op for mock).
        if hasattr(evaluator, "_session_id"):
            evaluator._session_id = state.session_id
        try:
            output = evaluator.evaluate(
                EvaluatorInput(
                    question=last.question,
                    answer=answer,
                    rubric_type=DEFAULT_RUBRIC_TYPE,
                    level=state.level,
                )
            )
        except Exception as exc:  # noqa: BLE001 - one bad turn must not kill the interview
            logger.warning(
                "Evaluator failed on turn %d (%s) - leaving turn unevaluated",
                len(state.history),
                exc,
            )
            return {}
        history = [*state.history[:-1], last.model_copy(update={"evaluation": output})]
        scores = topic_scores(history)
        weak = sorted(
            t for t, avg in scores.items() if avg < interview.pass_score
        )
        return {"history": history, "scores": scores, "weak_topics": weak}

    return evaluate
