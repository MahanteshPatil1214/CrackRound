"""Input guard node (Day 6): classify the answer, then handle it once.

Sits between ``wait_for_answer`` and ``evaluate``. Classification comes
from agent/input_guard.py (rules first, one small LLM call only when the
rules are inconclusive); the verdict lands in ``state.input_class`` and on
the turn itself (``Turn.input_class``).

Step 6 handling, decided by :func:`route_after_guard`:

- ``valid`` / ``very_long``  -> evaluate (the evaluator truncates long
  answers, which is the documented handling for very_long);
- a handled class with redirect budget left -> the node sets
  ``pending_redirect`` (one line per class, from config/input_guard.yaml)
  and the router sends the interview back to ``wait_for_answer`` so the
  candidate retries the SAME question;
- a handled class with the budget spent -> the router skips ``evaluate``
  entirely: the turn stays unevaluated and decide() advances. A score is
  never invented for an answer that was never given.

``end`` and a missing history classify nothing. The node never raises.
"""
from __future__ import annotations

import logging
from typing import Callable

from llm.client import LLMClient

from ..config_loader import InterviewConfig
from ..input_guard import (
    HANDLED_CLASSES,
    NEEDS_CHECK,
    GuardConfig,
    GuardResult,
    classify_answer,
    llm_check,
    load_guard,
)
from ..state import InterviewState

logger = logging.getLogger("agent.nodes.guard")


def make_guard_node(
    llm: LLMClient, interview: InterviewConfig, guard: GuardConfig | None = None
) -> Callable[[InterviewState], dict]:
    """Build the guard node around one config (thresholds from YAML)."""
    cfg = guard or load_guard()

    def guard_node(state: InterviewState) -> dict:
        """Classify the answer just recorded; stamp it and maybe redirect."""
        if state.end_requested or not state.history:
            return {}
        last = state.history[-1]
        question = state.current_question or last.question
        result = classify_answer(
            last.answer,
            question=question,
            expected_points=last.expected_points or state.current_expected_points,
            interview=interview,
            guard=cfg,
        )
        if result.input_class == NEEDS_CHECK:
            verdict = llm_check(
                llm,
                question=question,
                answer=last.answer,
                topic=state.current_topic or last.topic,
                guard=cfg,
            )
            result = GuardResult(verdict, f"llm check ({result.reason})")
        logger.info("input guard: %s (%s)", result.input_class, result.reason)

        updates: dict = {
            "input_class": result.input_class,
            # Stamp the verdict on the turn so the summary and the quality
            # report can explain a turn that never got a score.
            "history": [
                *state.history[:-1],
                last.model_copy(update={"input_class": result.input_class}),
            ],
        }
        # Step 6: ask again at most once per question, with this class's line.
        if (
            result.input_class in HANDLED_CLASSES
            and state.redirects_used < cfg.max_redirects
        ):
            updates["pending_redirect"] = cfg.redirects[result.input_class]
            updates["redirects_used"] = state.redirects_used + 1
        return updates

    return guard_node


def route_after_guard(state: InterviewState) -> str:
    """Router for the conditional edge after ``guard``.

    ``pending_redirect`` was just set by the node -> ask again;
    a handled class without budget -> skip scoring (decide advances);
    everything else (valid, very_long, typed 'end') -> evaluate, which is
    also the pre-Day-6 path for ``end``.
    """
    if state.end_requested:
        return "evaluate"
    if state.pending_redirect:
        return "wait_for_answer"
    if state.input_class in HANDLED_CLASSES:
        return "adapt"  # redirect already shown: no repeat, no fake score
    return "evaluate"
