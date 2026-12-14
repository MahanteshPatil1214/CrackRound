"""RealEvaluator: LLM-backed evaluator with structured JSON output (Dev B, Day 1).

Implements EvaluatorProtocol so the graph can swap it in with EVALUATOR=real.
Uses the evaluator prompt template + rubric YAML, calls the LLM, and validates
the JSON response against EvaluatorOutput's Pydantic schema.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time

import requests
from pydantic import ValidationError

from llm.client import LLMClient, get_llm_client, load_prompt, render_prompt

from .contracts import EvaluatorInput, EvaluatorOutput
from .rubric_loader import format_rubric_for_prompt, get_criteria_names, load_rubric

logger = logging.getLogger("agent.real_evaluator")

# Retry budget for malformed JSON / schema violations from the LLM.
MAX_RETRIES = 2

# Backoff seconds for rate-limit (429) retries.
RATE_LIMIT_BACKOFF = [2.0, 5.0]

# Prompt template for the evaluator.
EVALUATOR_PROMPT_FILE = "evaluator_v1.md"

# Rough cost-per-token rates (USD) for supported providers. These are
# approximate and will drift as providers change pricing — good enough for
# budgeting visibility until a proper billing service exists.
COST_PER_TOKEN: dict[str, dict[str, float]] = {
    # Groq free tier: $0 for now, but we log tokens for quota awareness.
    "groq": {"prompt": 0.0, "completion": 0.0},
    # OpenAI gpt-4o-mini as a rough fallback.
    "openai": {"prompt": 0.15e-6, "completion": 0.60e-6},
}
DEFAULT_COST_RATE = {"prompt": 0.0, "completion": 0.0}

# Appended to the prompt on retry so the LLM can fix its output.
REPAIR_SUFFIX = (
    "\n\n--- RETRY ---\n"
    "Your previous reply could not be parsed. The error was:\n"
    "{error}\n\n"
    "Please output ONLY a valid JSON object matching the schema above. "
    "No markdown, no commentary, no extra text."
)


def _extract_json(text: str) -> str:
    """Extract the first JSON object from LLM output.

    The model is told to output JSON only, but sometimes wraps it in
    markdown code fences or adds stray text. Uses json.JSONDecoder to
    find the first valid JSON object boundary instead of greedy regex.
    """
    # Try to find JSON inside code fences first.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    # Fall back to json.JSONDecoder.raw_decode to find the first { and
    # parse exactly one object (avoids greedy regex swallowing junk).
    idx = text.find("{")
    if idx != -1:
        try:
            decoder = json.JSONDecoder()
            obj, end = decoder.raw_decode(text, idx)
            return json.dumps(obj)
        except json.JSONDecodeError:
            pass
    return text


def _validate_criteria(output: EvaluatorOutput, expected_criteria: list[str]) -> None:
    """Raise ValueError if the LLM returned wrong criterion names."""
    got = set(output.scores.keys())
    expected = set(expected_criteria)
    if got != expected:
        missing = expected - got
        extra = got - expected
        parts = []
        if missing:
            parts.append(f"missing: {sorted(missing)}")
        if extra:
            parts.append(f"unexpected: {sorted(extra)}")
        raise ValueError(f"Criteria mismatch: {', '.join(parts)}")


def _normalize_quotes(text: str) -> str:
    """Normalise Unicode hyphens and smart quotes for substring comparison.

    LLMs often convert non-breaking hyphens (U+2011), en dashes (U+2013),
    em dashes (U+2014), smart quotes, etc. into their ASCII equivalents
    when quoting from the answer, causing exact substring matches to fail.
    """
    return (
        text
        .replace("‑", "-")  # non-breaking hyphen
        .replace("–", "-")  # en dash
        .replace("—", "-")  # em dash
        .replace("‐", "-")  # hyphen
        .replace("‒", "-")  # figure dash
        .replace("―", "-")  # horizontal bar
        .replace("­", "")   # soft hyphen (drop)
        .replace("‘", "'")  # left single quote
        .replace("’", "'")  # right single quote
        .replace("“", '"')  # left double quote
        .replace("”", '"')  # right double quote
    )


def _validate_evidence_quotes(output: EvaluatorOutput, answer: str) -> None:
    """Raise ValueError if any evidence quote is not a substring of the answer.

    Normalises Unicode hyphens and smart quotes before comparing, since
    LLMs frequently swap these characters when quoting.
    """
    normalised_answer = _normalize_quotes(answer)
    bad_quotes = [
        q for q in output.evidence_quotes
        if q not in answer and _normalize_quotes(q) not in normalised_answer
    ]
    if bad_quotes:
        raise ValueError(
            f"Evidence quotes are not exact substrings of the answer: {bad_quotes}"
        )


class RealEvaluator:
    """LLM-backed evaluator with structured JSON output and schema validation.

    Parameters
    ----------
    llm : LLMClient | None
        Injected LLM client; falls back to get_llm_client() from .env.
    memory : object | None
        Optional memory store with a ``log_llm_call()`` method (e.g.
        ``SQLiteMemory``). When provided together with ``session_id``,
        every LLM call is logged for token/cost tracking.
    session_id : str | None
        Current interview session ID; required for token logging.
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        memory: object | None = None,
        session_id: str | None = None,
    ) -> None:
        self.llm = llm or get_llm_client()
        self._prompt_template = load_prompt(EVALUATOR_PROMPT_FILE)
        self._memory = memory
        self._session_id = session_id
        # Evaluator benefits from lower temperature for consistent scoring.
        # Read EVALUATOR_TEMPERATURE from env; fall back to None (use client default).
        _eval_temp = os.getenv("EVALUATOR_TEMPERATURE")
        self._temperature: float | None = float(_eval_temp) if _eval_temp else None

    def _log_usage(self, usage) -> None:
        """Log an LLM call's token usage and estimated cost to the memory store."""
        if self._memory is None or self._session_id is None:
            return
        log_fn = getattr(self._memory, "log_llm_call", None)
        if log_fn is None:
            return
        # Estimate cost from the rate table (defaults to 0.0 for unknown providers).
        provider = getattr(self.llm, "provider", "")
        rates = COST_PER_TOKEN.get(provider, DEFAULT_COST_RATE)
        cost = (
            usage.prompt_tokens * rates["prompt"]
            + usage.completion_tokens * rates["completion"]
        )
        try:
            log_fn(
                session_id=self._session_id,
                call_type="evaluator",
                model=usage.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost=round(cost, 8),
            )
        except Exception:
            logger.debug("Failed to log evaluator LLM usage", exc_info=True)

    def evaluate(self, input: EvaluatorInput) -> EvaluatorOutput:
        """Score one answer through the LLM with schema-validated JSON output.

        On parse/validation failure, retries with a repair prompt that includes
        the error message so the LLM can fix its output. Transport errors
        (429 rate-limit, 5xx) are retried with exponential backoff; other HTTP
        errors fail immediately with a clear message.
        """
        rubric = load_rubric(input.rubric_type)
        criteria_names = get_criteria_names(rubric)
        rubric_text = format_rubric_for_prompt(rubric)

        base_prompt = render_prompt(self._prompt_template, {
            "level": input.level,
            "question": input.question,
            "answer": input.answer,
            "rubric_type": input.rubric_type,
            "rubric_criteria": rubric_text,
        })

        last_error: Exception | None = None
        prompt = base_prompt

        # Temporarily lower temperature for scoring consistency.
        original_temp = self.llm.temperature
        if self._temperature is not None:
            self.llm.temperature = self._temperature

        try:
            for attempt in range(1, MAX_RETRIES + 1):
                # --- LLM call with transport error handling ---
                try:
                    result = self.llm.complete(prompt)
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else 0
                    if status == 429 or status >= 500:
                        # Rate-limited or server error: backoff and retry.
                        backoff = RATE_LIMIT_BACKOFF[min(attempt - 1, len(RATE_LIMIT_BACKOFF) - 1)]
                        logger.warning(
                            "Evaluator attempt %d/%d: HTTP %d — backing off %.1fs",
                            attempt, MAX_RETRIES, status, backoff,
                        )
                        time.sleep(backoff)
                        last_error = exc
                        continue
                    # Non-retryable HTTP error (401, 403, etc.): fail immediately.
                    raise RuntimeError(
                        f"Evaluator HTTP error (not retryable): {status} {exc}"
                    ) from exc
                except requests.ConnectionError as exc:
                    backoff = RATE_LIMIT_BACKOFF[min(attempt - 1, len(RATE_LIMIT_BACKOFF) - 1)]
                    logger.warning(
                        "Evaluator attempt %d/%d: connection error — backing off %.1fs",
                        attempt, MAX_RETRIES, backoff,
                    )
                    time.sleep(backoff)
                    last_error = exc
                    continue

                self._log_usage(result.usage)

                # --- Parse and validate ---
                raw = result.text
                try:
                    json_str = _extract_json(raw)
                    data = json.loads(json_str)
                    output = EvaluatorOutput(**data)
                    _validate_criteria(output, criteria_names)
                    _validate_evidence_quotes(output, input.answer)
                    return output
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    last_error = exc
                    logger.warning(
                        "Evaluator attempt %d/%d failed: %s — raw output: %s",
                        attempt, MAX_RETRIES, exc, raw[:300],
                    )
                    # Append repair context so the LLM can fix its output.
                    prompt = base_prompt + REPAIR_SUFFIX.format(error=str(exc)[:200])

            raise RuntimeError(
                f"Evaluator failed after {MAX_RETRIES} attempts. "
                f"Last error: {last_error}"
            )
        finally:
            # Restore original temperature so shared client isn't affected.
            self.llm.temperature = original_temp
