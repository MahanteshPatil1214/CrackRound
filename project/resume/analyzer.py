"""Resume Analyzer agent: LLM-backed extraction of structured resume facts.

Takes raw resume text (from parser.py) and returns a validated
``ResumeAnalysis`` matching Dev A's contract in ``resume_contract.py``.

Uses the same retry/repair pattern as the evaluator:
- JSON extraction with code-fence stripping
- Pydantic validation against ResumeAnalysis
- Repair prompt on parse failure with the error message
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import requests
from pydantic import ValidationError

from agent.resume_contract import ResumeAnalysis
from llm.client import LLMClient, get_llm_client, load_prompt, render_prompt

logger = logging.getLogger("resume.analyzer")

# Retry budget for malformed JSON / schema violations from the LLM.
MAX_RETRIES = 2

# Backoff seconds for rate-limit (429) retries.
RATE_LIMIT_BACKOFF = [2.0, 5.0]

# Prompt template for the analyzer.
ANALYZER_PROMPT_FILE = "resume_analyzer_v1.md"

# Appended to the prompt on retry.
REPAIR_SUFFIX = (
    "\n\n--- RETRY ---\n"
    "Your previous reply could not be parsed. The error was:\n"
    "{error}\n\n"
    "Please output ONLY a valid JSON object matching the schema above. "
    "No markdown, no commentary, no extra text."
)


def _extract_json(text: str) -> str:
    """Extract the first JSON object from LLM output."""
    # Code fences first.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    # raw_decode fallback.
    idx = text.find("{")
    if idx != -1:
        try:
            decoder = json.JSONDecoder()
            obj, end = decoder.raw_decode(text, idx)
            return json.dumps(obj)
        except json.JSONDecodeError:
            pass
    return text


class ResumeAnalyzer:
    """LLM-backed resume analyzer with structured JSON output.

    Parameters
    ----------
    llm : LLMClient | None
        Injected LLM client; falls back to get_llm_client() from .env.
    memory : object | None
        Optional memory store for token logging (same interface as evaluator).
    session_id : str | None
        Current session ID for token logging.
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        memory: object | None = None,
        session_id: str | None = None,
    ) -> None:
        self.llm = llm or get_llm_client()
        self._prompt_template = load_prompt(ANALYZER_PROMPT_FILE)
        self._memory = memory
        self._session_id = session_id
        # Use a lower temperature for consistent extraction.
        _temp = os.getenv("ANALYZER_TEMPERATURE")
        self._temperature: float | None = float(_temp) if _temp else 0.2

    def analyze(self, resume_text: str) -> ResumeAnalysis:
        """Extract structured facts from resume text.

        Parameters
        ----------
        resume_text : str
            Raw text extracted from a PDF resume.

        Returns
        -------
        ResumeAnalysis
            Validated structured output matching Dev A's contract.

        Raises
        ------
        RuntimeError
            If the LLM fails to produce valid output after retries.
        ValueError
            If resume_text is empty.
        """
        if not resume_text.strip():
            raise ValueError("Cannot analyze empty resume text")

        base_prompt = render_prompt(self._prompt_template, {
            "resume_text": resume_text,
        })

        last_error: Exception | None = None
        prompt = base_prompt

        # Temporarily lower temperature.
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
                        backoff = RATE_LIMIT_BACKOFF[min(attempt - 1, len(RATE_LIMIT_BACKOFF) - 1)]
                        logger.warning(
                            "Analyzer attempt %d/%d: HTTP %d — backing off %.1fs",
                            attempt, MAX_RETRIES, status, backoff,
                        )
                        time.sleep(backoff)
                        last_error = exc
                        continue
                    raise RuntimeError(
                        f"Analyzer HTTP error (not retryable): {status} {exc}"
                    ) from exc
                except requests.ConnectionError as exc:
                    backoff = RATE_LIMIT_BACKOFF[min(attempt - 1, len(RATE_LIMIT_BACKOFF) - 1)]
                    logger.warning(
                        "Analyzer attempt %d/%d: connection error — backing off %.1fs",
                        attempt, MAX_RETRIES, backoff,
                    )
                    time.sleep(backoff)
                    last_error = exc
                    continue

                # Log token usage.
                self._log_usage(result.usage)

                # --- Parse and validate ---
                raw = result.text
                try:
                    json_str = _extract_json(raw)
                    data = json.loads(json_str)
                    output = ResumeAnalysis(**data)
                    return output
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    last_error = exc
                    logger.warning(
                        "Analyzer attempt %d/%d failed: %s — raw output: %s",
                        attempt, MAX_RETRIES, exc, raw[:300],
                    )
                    prompt = base_prompt + REPAIR_SUFFIX.format(error=str(exc)[:200])

            raise RuntimeError(
                f"Resume analyzer failed after {MAX_RETRIES} attempts. "
                f"Last error: {last_error}"
            )
        finally:
            self.llm.temperature = original_temp

    def _log_usage(self, usage) -> None:
        """Log an LLM call's token usage to the memory store if configured."""
        if self._memory is None or self._session_id is None:
            return
        log_fn = getattr(self._memory, "log_llm_call", None)
        if log_fn is None:
            return
        try:
            log_fn(
                session_id=self._session_id,
                call_type="analyzer",
                model=usage.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
            )
        except Exception:
            logger.debug("Failed to log analyzer LLM usage", exc_info=True)


def analyze_resume_file(
    pdf_path: str | Path,
    llm: LLMClient | None = None,
) -> ResumeAnalysis:
    """Convenience: parse a PDF and analyze it in one call.

    Parameters
    ----------
    pdf_path : str | Path
        Path to the PDF resume.
    llm : LLMClient | None
        Optional LLM client override.

    Returns
    -------
    ResumeAnalysis
        Structured resume facts.
    """
    from resume.parser import extract_text_from_pdf

    text = extract_text_from_pdf(pdf_path)
    if not text:
        raise ValueError(
            f"Could not extract text from {pdf_path} — "
            "likely a scanned/image PDF (OCR not yet supported)"
        )
    analyzer = ResumeAnalyzer(llm=llm)
    return analyzer.analyze(text)
