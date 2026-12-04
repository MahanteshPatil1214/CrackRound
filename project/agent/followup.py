"""Follow-up generation: type selection, LLM call, and the answer-link check (Day 2).

A follow-up must reference something the candidate actually said. ``has_link``
enforces that with N-word phrase overlap; ``generate_followup`` regenerates
once when the check fails and never lets a bad follow-up crash the interview.
"""
from __future__ import annotations

import logging
import re

from llm.client import LLMClient, load_prompt, render_prompt

from .config_loader import AnswerConfig, FollowUpConfig, InterviewConfig
from .contracts import EvaluatorOutput
from .text_utils import truncate, word_count

logger = logging.getLogger("agent.followup")

FOLLOWUP_PROMPT_FILE = "followup_v1.md"

FOLLOWUP_TYPES: tuple[str, ...] = ("clarify", "probe_deeper", "correct_gently", "edge_case")

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def select_followup_type(
    answer: str,
    evaluation: EvaluatorOutput,
    difficulty: str,
    follow_up: FollowUpConfig,
) -> str:
    """Pick one follow-up type from the answer and its evaluation.

    Priority: wrong answer -> correct_gently; vague answer -> clarify;
    hard difficulty -> edge_case; strong answer -> probe_deeper; else clarify.
    """
    correctness = evaluation.scores.get("correctness", 3)
    if correctness <= follow_up.correct_gently_max_correctness:
        return "correct_gently"
    if word_count(answer) <= follow_up.clarify_max_words:
        return "clarify"
    if difficulty.strip().lower() == "hard":
        return "edge_case"
    if correctness >= follow_up.probe_min_correctness:
        return "probe_deeper"
    return "clarify"


def _ngrams(text: str, n: int) -> set[str]:
    """Lower-cased word N-grams of ``text``."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def has_link(followup: str, answer: str, ngram: int) -> bool:
    """True when the follow-up shares an ``ngram``-word phrase with the answer.

    Too-short answers (< ngram words) cannot be checked and pass, so a
    terse reply like "I don't know" never blocks the interview.
    """
    if not followup.strip():
        return False
    answer_tokens = _TOKEN_RE.findall(answer.lower())
    if len(answer_tokens) < ngram:
        return True
    return bool(_ngrams(followup, ngram) & _ngrams(answer, ngram))


def _prompt_values(
    *,
    role: str,
    level: str,
    level_description: str,
    difficulty: str,
    difficulty_edge_cases: str,
    topic: str,
    question: str,
    answer: str,
    evaluation: EvaluatorOutput,
    expected_points: list[str],
    followup_type: str,
    previous_followup: str,
) -> dict[str, str]:
    """All {{placeholders}} of prompts/followup_v1.md as strings."""
    scores = ", ".join(f"{k}={v}" for k, v in evaluation.scores.items())
    quotes = "; ".join(evaluation.evidence_quotes) or "(none)"
    points = "; ".join(expected_points) or "(not tracked for this question)"
    return {
        "mode": "follow-up",  # consumed by test fakes; not a prompt placeholder
        "role": role,
        "level": level,
        "level_description": level_description,
        "difficulty": difficulty,
        "difficulty_edge_cases": difficulty_edge_cases,
        "topic": topic,
        "question": question,
        "answer": answer,
        "scores": scores,
        "feedback": evaluation.feedback,
        "evidence_quotes": quotes,
        "expected_points": points,
        "followup_type": followup_type,
        "previous_followup": previous_followup,
    }


def generate_followup(
    llm: LLMClient,
    *,
    role: str,
    level: str,
    level_description: str,
    difficulty: str,
    difficulty_edge_cases: str,
    topic: str,
    question: str,
    answer: str,
    evaluation: EvaluatorOutput,
    expected_points: list[str],
    interview: InterviewConfig,
) -> str:
    """Generate one follow-up question linked to the candidate's answer.

    Retries exactly once with the rejected attempt shown when the link check
    fails; if it still fails, logs a warning and returns the second attempt
    (a live interview never crashes over a follow-up).
    """
    answer_ctx = truncate(answer, interview.answers.max_chars_for_context)
    followup_type = select_followup_type(
        answer, evaluation, difficulty, interview.follow_up
    )
    values = _prompt_values(
        role=role,
        level=level,
        level_description=level_description,
        difficulty=difficulty,
        difficulty_edge_cases=difficulty_edge_cases,
        topic=topic,
        question=question,
        answer=answer_ctx,
        evaluation=evaluation,
        expected_points=expected_points,
        followup_type=followup_type,
        previous_followup="(none)",
    )
    template = load_prompt(FOLLOWUP_PROMPT_FILE)
    first = llm.complete(render_prompt(template, values), variables=values).text.strip()
    if has_link(first, answer_ctx, interview.follow_up.link_ngram):
        return first

    values["previous_followup"] = first or "(empty)"
    second = llm.complete(render_prompt(template, values), variables=values).text.strip()
    if not has_link(second, answer_ctx, interview.follow_up.link_ngram):
        logger.warning(
            "Follow-up still does not reference the answer after retry; "
            "accepting: %r",
            second[:120],
        )
    return second
