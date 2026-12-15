"""Input guard node (Day 6): classify the answer before it is scored.

Sits between ``wait_for_answer`` and ``evaluate``. It records the verdict
for the last answer in ``state.input_class`` (step 6 routes on it); for now
it is a pass-through - classification never changes what happens next.

Rules run first (agent/input_guard.py); only an inconclusive verdict with
no topical overlap costs one small LLM call. ``end`` and a missing history
classify nothing.
"""
from __future__ import annotations

import logging
from typing import Callable

from llm.client import LLMClient

from ..config_loader import InterviewConfig
from ..input_guard import (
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
        """Classify the answer just recorded; store the verdict in state."""
        if state.end_requested or not state.history:
            return {}
        last = state.history[-1]
        question = state.current_question or last.question
        result = classify_answer(
            last.answer,
            question=question,
            expected_points=last.expected_points or state.current_expected_points,
            previous_answers=[turn.answer for turn in state.history[:-1]],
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
        return {"input_class": result.input_class}

    return guard_node
