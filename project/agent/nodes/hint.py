"""Hint node: one short hint when the candidate struggles, then one retry (Day 4).

Sits between ``adapt`` and ``decide``:

- it fires when the controller raised ``hint_flag`` (weak answer) or the
  candidate answered "I don't know" (same patterns as the decide node);
- at most ``max_hints_per_question`` hints per question: the node returns the
  hint as ``pending_hint``, and the router sends the interview back to
  ``wait_for_answer`` so the candidate retries the SAME question;
- when the retry still cannot be answered, ``neutral_line`` says one neutral
  sentence and the decide node moves on. Empty answers never trigger a hint.

All wording comes from prompts/ (hint_v2.md, offline_hint_v1.md,
neutral_line_v1.md); the LLM call goes through llm/client.py with token
logging like every other call, and a message the Day-6 linter flags is
regenerated exactly once before it is shown.
"""
from __future__ import annotations

import logging
from typing import Callable

from llm.client import LLMClient, load_prompt, render_prompt
from tools.quality_checks import regenerate_once

from ..config_loader import InterviewConfig
from ..state import InterviewState
from ..text_utils import truncate, word_count

logger = logging.getLogger("agent.nodes.hint")


def _is_unknown(answer: str, interview: InterviewConfig) -> bool:
    """A non-empty short "I don't know" style answer.

    Empty answers never count: decide() advances on them and no hint can
    revive an answer the candidate did not even attempt.
    """
    text = answer.strip().lower()
    if not text or word_count(answer) > interview.answers.unknown_max_words:
        return False
    return any(pattern in text for pattern in interview.answers.unknown_patterns)


def _hint_values(state: InterviewState, interview: InterviewConfig) -> dict[str, str]:
    """Every placeholder hint_v2.md and offline_hint_v1.md may need."""
    last = state.history[-1]
    points = last.expected_points or state.current_expected_points
    topic = state.current_topic or last.topic
    return {
        "mode": "hint",
        "level": state.level,
        "difficulty": state.current_difficulty or state.difficulty,
        "topic": topic,
        "question": state.current_question or last.question,
        "answer": truncate(last.answer, interview.answers.max_chars_for_context)
        or "(empty answer)",
        "expected_points": "; ".join(points) or "(none)",
        "hint_focus": "; ".join(points) or topic,
    }


def _generate_hint(llm: LLMClient, state: InterviewState, interview: InterviewConfig) -> str:
    """One short hint via the LLM, falling back to the offline template."""
    values = _hint_values(state, interview)
    prompt = render_prompt(load_prompt("hint_v2.md"), values)
    try:
        reply = llm.complete(prompt, variables=values)
        text = reply.text.strip()
        # Day 6: a flagged hint is regenerated exactly once, never more.
        if text:
            text = regenerate_once(llm, prompt, values, text)
    except Exception as exc:  # noqa: BLE001 - a hint must never kill the turn
        logger.warning("Hint LLM call failed (%s); using the offline template", exc)
        text = ""
    if not text:
        text = render_prompt(load_prompt("offline_hint_v1.md"), values)
    return text


def make_hint_node(
    llm: LLMClient, interview: InterviewConfig
) -> Callable[[InterviewState], dict]:
    """Build the hint node around one interview config."""

    def hint(state: InterviewState) -> dict:
        """Hint once per question, or say one neutral line and move on."""
        if state.end_requested or not state.history:
            return {}
        last = state.history[-1]
        unknown = _is_unknown(last.answer, interview)
        if not (state.hint_flag or unknown):
            return {"hint_flag": False}  # doing fine - no hint, no neutral line

        if state.hints_used >= interview.max_hints_per_question:
            updates: dict = {"hint_flag": False}
            if unknown:
                # retried once and still cannot answer: one neutral line, then
                # the decide node moves on to the next topic.
                updates["neutral_line"] = render_prompt(
                    load_prompt("neutral_line_v1.md"),
                    {"topic": state.current_topic or last.topic},
                )
            return updates

        return {
            "pending_hint": _generate_hint(llm, state, interview),
            "hints_used": state.hints_used + 1,
            "hints_total": state.hints_total + 1,
            "hint_flag": False,
        }

    return hint
