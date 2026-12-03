"""RealEvaluator: LLM-backed evaluator with structured JSON output (Dev B, Day 1).

Implements EvaluatorProtocol so the graph can swap it in with EVALUATOR=real.
Uses the evaluator prompt template + rubric YAML, calls the LLM, and validates
the JSON response against EvaluatorOutput's Pydantic schema.
"""
from __future__ import annotations

import json
import logging
import re

from pydantic import ValidationError

from llm.client import LLMClient, get_llm_client, load_prompt, render_prompt

from .contracts import EvaluatorInput, EvaluatorOutput
from .rubric_loader import format_rubric_for_prompt, get_criteria_names, load_rubric

logger = logging.getLogger("agent.real_evaluator")

# Retry budget for malformed JSON / schema violations from the LLM.
MAX_RETRIES = 2

# Prompt template for the evaluator.
EVALUATOR_PROMPT_FILE = "evaluator_v1.md"


def _extract_json(text: str) -> str:
    """Extract the first JSON object from LLM output.

    The model is told to output JSON only, but sometimes wraps it in
    markdown code fences or adds stray text. This extracts the first
    ``{...}`` block.
    """
    # Try to find JSON inside code fences first.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    # Fall back to first { ... } block.
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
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


class RealEvaluator:
    """LLM-backed evaluator with structured JSON output and schema validation.

    Parameters
    ----------
    llm : LLMClient | None
        Injected LLM client; falls back to get_llm_client() from .env.
    """

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or get_llm_client()
        self._prompt_template = load_prompt(EVALUATOR_PROMPT_FILE)

    def evaluate(self, input: EvaluatorInput) -> EvaluatorOutput:
        """Score one answer through the LLM with schema-validated JSON output."""
        rubric = load_rubric(input.rubric_type)
        criteria_names = get_criteria_names(rubric)
        rubric_text = format_rubric_for_prompt(rubric)

        prompt = render_prompt(self._prompt_template, {
            "level": input.level,
            "question": input.question,
            "answer": input.answer,
            "rubric_type": input.rubric_type,
            "rubric_criteria": rubric_text,
        })

        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            result = self.llm.complete(prompt)
            raw = result.text
            try:
                json_str = _extract_json(raw)
                data = json.loads(json_str)
                output = EvaluatorOutput(**data)
                _validate_criteria(output, criteria_names)
                return output
            except (json.JSONDecodeError, ValidationError, ValueError, KeyError) as exc:
                last_error = exc
                logger.warning(
                    "Evaluator attempt %d/%d failed: %s — raw output: %s",
                    attempt,
                    MAX_RETRIES,
                    exc,
                    raw[:300],
                )

        raise RuntimeError(
            f"Evaluator failed after {MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        )
