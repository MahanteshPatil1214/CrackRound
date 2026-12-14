"""LLM-backed interview report generator.

Takes session data from SQLiteMemory (or any MemoryProtocol store) and
produces a structured ``InterviewReport`` with per-question feedback,
overall summary (strengths / gaps / top-3 topics), and progress versus
the previous session.

Uses the same retry/repair pattern as the evaluator and analyzer.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import requests
from pydantic import BaseModel, Field, ValidationError

from llm.client import LLMClient, get_llm_client, load_prompt, render_prompt

logger = logging.getLogger("report.generator")

MAX_RETRIES = 2
RATE_LIMIT_BACKOFF = [2.0, 5.0]
REPORT_PROMPT_FILE = "report_v1.md"

REPAIR_SUFFIX = (
    "\n\n--- RETRY ---\n"
    "Your previous reply could not be parsed. The error was:\n"
    "{error}\n\n"
    "Please output ONLY a valid JSON object matching the schema above. "
    "No markdown, no commentary, no extra text."
)


# ---------------------------------------------------------------------------
# Pydantic models for the report
# ---------------------------------------------------------------------------

class QuestionReport(BaseModel):
    """Per-question breakdown in the report."""

    question: str
    topic: str = ""
    candidate_answer_excerpt: str = ""
    scores: dict[str, int] = Field(default_factory=dict)
    average_score: float = 0.0
    feedback: str = ""
    model_answer_excerpt: str = ""
    verdict: str = "needs_work"  # strong / adequate / needs_work


class TopicRecommendation(BaseModel):
    """One topic in the top-3 to practice."""

    topic: str
    reason: str = ""


class ReportSummary(BaseModel):
    """Overall interview summary."""

    overall_average: float = 0.0
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    top_3_topics_to_practice: list[TopicRecommendation] = Field(default_factory=list)


class ProgressReport(BaseModel):
    """Progress versus the previous session (optional)."""

    improved_areas: list[str] = Field(default_factory=list)
    declined_areas: list[str] = Field(default_factory=list)
    overall_trend: str = "stable"  # improving / stable / declining
    trend_explanation: str = ""
    session_count: int = 1


class InterviewReport(BaseModel):
    """Full structured interview report."""

    per_question: list[QuestionReport] = Field(default_factory=list)
    summary: ReportSummary = Field(default_factory=ReportSummary)
    progress: ProgressReport | None = None


# ---------------------------------------------------------------------------
# JSON extraction (shared pattern)
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str:
    """Extract the first JSON object from LLM output."""
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    idx = text.find("{")
    if idx != -1:
        try:
            decoder = json.JSONDecoder()
            obj, _ = decoder.raw_decode(text, idx)
            return json.dumps(obj)
        except json.JSONDecodeError:
            pass
    return text


# ---------------------------------------------------------------------------
# Session data formatting helpers
# ---------------------------------------------------------------------------

def _format_session_data(history: list[dict], session_meta: dict | None = None) -> str:
    """Format session history + metadata into the prompt placeholder."""
    parts: list[str] = []

    if session_meta:
        parts.append(
            f"Role: {session_meta.get('role', 'unknown')}\n"
            f"Level: {session_meta.get('level', 'unknown')}\n"
            f"Difficulty: {session_meta.get('difficulty', 'unknown')}\n"
            f"Session ID: {session_meta.get('session_id', 'unknown')}\n"
        )

    for i, turn in enumerate(history, 1):
        scores_raw = turn.get("scores_json", "{}")
        try:
            scores = json.loads(scores_raw) if isinstance(scores_raw, str) else scores_raw
        except json.JSONDecodeError:
            scores = {}

        parts.append(
            f"--- Question {i} ---\n"
            f"Topic: {turn.get('topic', 'unknown')}\n"
            f"Question: {turn.get('question', '')}\n"
            f"Candidate answer: {turn.get('answer', '')}\n"
            f"Scores: {json.dumps(scores)}\n"
            f"Overall score: {turn.get('score', 0)}\n"
            f"Feedback: {turn.get('feedback', '')}\n"
            f"Model answer: {turn.get('model_answer', '')}\n"
        )

    return "\n".join(parts)


def _format_previous_session(prev_history: list[dict] | None) -> str:
    """Format the previous session's summary for the prompt."""
    if not prev_history:
        return "(No previous session)"

    topics: dict[str, list[float]] = {}
    all_scores: list[float] = []
    for turn in prev_history:
        score = float(turn.get("score", 0))
        topic = turn.get("topic", "unknown")
        all_scores.append(score)
        topics.setdefault(topic, []).append(score)

    overall = sum(all_scores) / len(all_scores) if all_scores else 0.0
    lines = [f"Previous session overall average: {overall:.1f}/5"]
    for topic, scores in topics.items():
        avg = sum(scores) / len(scores)
        lines.append(f"  {topic}: {avg:.1f}/5 ({len(scores)} questions)")
    lines.append(f"Total questions answered: {len(prev_history)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ReportGenerator
# ---------------------------------------------------------------------------

class ReportGenerator:
    """LLM-backed report generator with structured JSON output.

    Parameters
    ----------
    llm : LLMClient | None
        Injected LLM client; falls back to get_llm_client() from .env.
    memory : object | None
        SQLiteMemory (or any MemoryProtocol store) for fetching session data.
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        memory: object | None = None,
    ) -> None:
        self.llm = llm or get_llm_client()
        self._prompt_template = load_prompt(REPORT_PROMPT_FILE)
        self._memory = memory
        _temp = os.getenv("REPORT_TEMPERATURE")
        self._temperature: float | None = float(_temp) if _temp else 0.3

    def generate(
        self,
        session_history: list[dict],
        session_meta: dict | None = None,
        previous_history: list[dict] | None = None,
    ) -> InterviewReport:
        """Generate a report from session data.

        Parameters
        ----------
        session_history : list[dict]
            Answers from the current session (from SQLiteMemory.get_history
            or directly from InterviewState.history).
        session_meta : dict | None
            Session metadata (role, level, difficulty, session_id).
        previous_history : list[dict] | None
            Answers from the user's most recent previous session, for
            progress comparison. None if this is the first session.

        Returns
        -------
        InterviewReport
            Validated structured report.

        Raises
        ------
        RuntimeError
            If the LLM fails to produce valid output after retries.
        ValueError
            If session_history is empty.
        """
        if not session_history:
            raise ValueError("Cannot generate report for empty session")

        session_data = _format_session_data(session_history, session_meta)
        previous_data = _format_previous_session(previous_history)

        base_prompt = render_prompt(self._prompt_template, {
            "session_data": session_data,
            "previous_session": previous_data,
        })

        last_error: Exception | None = None
        prompt = base_prompt

        original_temp = self.llm.temperature
        if self._temperature is not None:
            self.llm.temperature = self._temperature

        try:
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    result = self.llm.complete(prompt)
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else 0
                    if status == 429 or status >= 500:
                        backoff = RATE_LIMIT_BACKOFF[min(attempt - 1, len(RATE_LIMIT_BACKOFF) - 1)]
                        logger.warning(
                            "Report attempt %d/%d: HTTP %d — backing off %.1fs",
                            attempt, MAX_RETRIES, status, backoff,
                        )
                        time.sleep(backoff)
                        last_error = exc
                        continue
                    raise RuntimeError(
                        f"Report HTTP error (not retryable): {status} {exc}"
                    ) from exc
                except requests.ConnectionError as exc:
                    backoff = RATE_LIMIT_BACKOFF[min(attempt - 1, len(RATE_LIMIT_BACKOFF) - 1)]
                    logger.warning(
                        "Report attempt %d/%d: connection error — backing off %.1fs",
                        attempt, MAX_RETRIES, backoff,
                    )
                    time.sleep(backoff)
                    last_error = exc
                    continue

                # Log token usage if memory is configured.
                self._log_usage(result.usage)

                # Parse and validate.
                raw = result.text
                try:
                    json_str = _extract_json(raw)
                    data = json.loads(json_str)
                    report = InterviewReport(**data)
                    return report
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    last_error = exc
                    logger.warning(
                        "Report attempt %d/%d failed: %s — raw: %s",
                        attempt, MAX_RETRIES, exc, raw[:300],
                    )
                    prompt = base_prompt + REPAIR_SUFFIX.format(error=str(exc)[:200])

            raise RuntimeError(
                f"Report generator failed after {MAX_RETRIES} attempts. "
                f"Last error: {last_error}"
            )
        finally:
            self.llm.temperature = original_temp

    def generate_from_memory(
        self,
        user_id: str,
        session_id: str,
        session_meta: dict | None = None,
    ) -> InterviewReport:
        """Generate a report by pulling session data from memory.

        Convenience method that queries SQLiteMemory for the current and
        previous session history, then calls generate().
        """
        if self._memory is None:
            raise RuntimeError("Memory store is required for generate_from_memory()")

        history = self._memory.get_history(user_id, session_id)
        if not history:
            raise ValueError(
                f"No answers found for user={user_id} session={session_id}"
            )

        # Find the previous session for progress comparison.
        previous_history: list[dict] | None = None
        if hasattr(self._memory, "get_user_sessions"):
            sessions = self._memory.get_user_sessions(user_id)
            # Sessions are ordered most-recent-first; find the one before this.
            prev_session_id: str | None = None
            found_current = False
            for sess in sessions:
                if sess["session_id"] == session_id:
                    found_current = True
                    continue
                if found_current:
                    prev_session_id = sess["session_id"]
                    break
            if prev_session_id:
                previous_history = self._memory.get_history(user_id, prev_session_id)

        return self.generate(
            session_history=history,
            session_meta=session_meta,
            previous_history=previous_history,
        )

    def _log_usage(self, usage: Any) -> None:
        """Log an LLM call's token usage to memory if configured."""
        if self._memory is None:
            return
        log_fn = getattr(self._memory, "log_llm_call", None)
        if log_fn is None:
            return
        try:
            log_fn(
                session_id=getattr(self, "_session_id", ""),
                call_type="report",
                model=usage.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
            )
        except Exception:
            logger.debug("Failed to log report LLM usage", exc_info=True)
