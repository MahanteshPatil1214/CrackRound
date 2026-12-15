"""Input guard (Day 6): classify the candidate's answer before it is scored.

Rules decide everything they can straight from config/input_guard.yaml -
empty, too short, gibberish, too long, echoing the question, copy-paste.
Only when the rules are inconclusive AND the reply shares no topical signal
with the question does a small LLM check (prompts/input_guard_v1.md) decide
``valid`` vs ``off_topic``. Every threshold and word list lives in YAML.

The guard never raises and never blocks: a failed or garbled LLM check
assumes ``valid``, so a classifier bug or a provider outage can only let a
weak answer through - never lose a real one.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from llm.client import PROJECT_ROOT, LLMClient, load_prompt, render_prompt

from .config_loader import InterviewConfig
from .text_utils import truncate

logger = logging.getLogger("agent.input_guard")

GUARD_PATH = PROJECT_ROOT / "config" / "input_guard.yaml"

# The eight classes plus the internal sentinel (a contract, not phrases).
VALID = "valid"
EMPTY = "empty"
TOO_SHORT = "too_short"
GIBBERISH = "gibberish"
VERY_LONG = "very_long"
ECHOES_QUESTION = "echoes_question"
COPY_PASTE = "copy_paste"
OFF_TOPIC = "off_topic"
NEEDS_CHECK = "needs_check"  # rules could not decide valid vs off_topic

# Classes whose answer is unusable as scored: step 6 asks again (one
# redirect per question) instead of sending them to the evaluator.
# very_long is deliberately absent - the evaluator truncates it.
HANDLED_CLASSES: frozenset[str] = frozenset(
    {EMPTY, TOO_SHORT, GIBBERISH, ECHOES_QUESTION, COPY_PASTE, OFF_TOPIC}
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_VOWELS = set("aeiou")


class GuardConfig(BaseModel):
    """Thresholds for classifying candidate answers (config/input_guard.yaml)."""

    min_words: int = Field(ge=1)
    max_words: int = Field(ge=1)
    gibberish_min_alpha_ratio: float = Field(gt=0, le=1)
    gibberish_min_vowel_ratio: float = Field(gt=0, le=1)
    echo_ngram: int = Field(ge=2)
    echo_min_ratio: float = Field(gt=0, le=1)
    copy_paste_min_points: int = Field(ge=1)
    min_shared_words: int = Field(ge=1)
    content_word_min_len: int = Field(ge=2)
    max_chars_for_llm_check: int = Field(ge=100)

    # Step 6: how often one question may be redirected (never repeated), and
    # the line shown per unusable class before the question is asked again.
    max_redirects: int = Field(ge=1)
    redirects: dict[str, str]

    @model_validator(mode="after")
    def _bounds_ordered(self) -> "GuardConfig":
        """A reply must be able to sit between the short and long cutoffs."""
        if self.max_words <= self.min_words:
            raise ValueError("max_words must be above min_words")
        missing = HANDLED_CLASSES - set(self.redirects)
        if missing:
            raise ValueError(
                f"redirects missing a line for: {', '.join(sorted(missing))}"
            )
        extra = set(self.redirects) - HANDLED_CLASSES
        if extra:
            raise ValueError(
                f"redirects has no handling for classes: {', '.join(sorted(extra))}"
            )
        empty = [k for k, v in self.redirects.items() if not str(v).strip()]
        if empty:
            raise ValueError(f"redirect lines must not be blank: {', '.join(empty)}")
        return self


@dataclass(frozen=True)
class GuardResult:
    """One classification verdict plus a human reason for the logs."""

    input_class: str
    reason: str


def _read_yaml(path: Path) -> dict:
    """Load one YAML file or fail with a clear path-specific error."""
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


@lru_cache(maxsize=1)
def load_guard(path: str = str(GUARD_PATH)) -> GuardConfig:
    """Load and validate input_guard.yaml once per process (cached)."""
    data = _read_yaml(Path(path))
    if "input_guard" not in data:
        raise ValueError(f"{path}: missing top-level 'input_guard' section")
    return GuardConfig(**data["input_guard"])


# --- token helpers ----------------------------------------------------------


def _tokens(text: str) -> list[str]:
    """Lower-cased word tokens of ``text``."""
    return _TOKEN_RE.findall(text.lower())


def _ngrams(tokens: list[str], n: int) -> set[str]:
    """Word N-grams of a token list."""
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _alpha_ratio(text: str) -> float:
    """Letters as a share of non-space characters (1.0 for prose/code)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)


def _vowel_ratio(tokens: list[str]) -> int | float:
    """Share of tokens that contain at least one vowel."""
    if not tokens:
        return 0.0
    return sum(any(c in _VOWELS for c in token) for token in tokens) / len(tokens)


def _content_words(tokens: list[str], guard: GuardConfig) -> list[str]:
    """Tokens long enough to carry topical meaning."""
    return [t for t in tokens if len(t) >= guard.content_word_min_len]


# --- rules ------------------------------------------------------------------


def _echoes(text: str, question: str, guard: GuardConfig) -> bool:
    """The reply repeats the question: a shared phrase or near-full echo."""
    answer_tokens = _tokens(text)
    question_tokens = _tokens(question)
    if len(question_tokens) >= guard.echo_ngram:
        if _ngrams(answer_tokens, guard.echo_ngram) & _ngrams(
            question_tokens, guard.echo_ngram
        ):
            return True
    content = _content_words(question_tokens, guard)
    if content:
        shared = len(set(content) & set(answer_tokens))
        if shared / len(content) >= guard.echo_min_ratio:
            return True
    return False


def _copies(text: str, expected_points: list[str], guard: GuardConfig) -> bool:
    """The reply pastes the grading points verbatim.

    Only external content counts as copy-paste: an answer that merely
    repeats an earlier one is the candidate reusing their own words (a
    hint retry legitimately resubmits), so it is scored normally.
    """
    lowered = text.lower()
    hits = sum(
        1 for point in expected_points if point.strip() and point.strip().lower() in lowered
    )
    return hits >= guard.copy_paste_min_points


def _shared_with_question(text: str, question: str, guard: GuardConfig) -> int:
    """How many content words of the question appear in the reply."""
    return len(
        set(_content_words(_tokens(question), guard)) & set(_tokens(text))
    )


def _is_unknown_reply(text: str, interview: InterviewConfig) -> bool:
    """A short "I don't know" style reply - the hint flow owns these."""
    words = text.lower().split()
    if len(words) > interview.answers.unknown_max_words:
        return False
    return any(pattern in text.lower() for pattern in interview.answers.unknown_patterns)


def classify_answer(
    answer: str,
    *,
    question: str,
    expected_points: list[str],
    interview: InterviewConfig,
    guard: GuardConfig,
) -> GuardResult:
    """Classify one reply with rules alone.

    Returns ``NEEDS_CHECK`` when the rules cannot decide ``valid`` vs
    ``off_topic`` - the caller then runs the small LLM check.
    """
    text = answer.strip()
    if not text:
        return GuardResult(EMPTY, "no text")
    if _is_unknown_reply(text, interview):
        return GuardResult(VALID, "known 'I don't know' reply; the hint flow owns it")

    words = text.lower().split()
    if len(words) < guard.min_words:
        return GuardResult(TOO_SHORT, f"{len(words)} words < {guard.min_words}")

    alpha = _alpha_ratio(text)
    vowel = _vowel_ratio(_tokens(text))
    if alpha < guard.gibberish_min_alpha_ratio or vowel < guard.gibberish_min_vowel_ratio:
        return GuardResult(
            GIBBERISH, f"alpha={alpha:.2f} vowel={vowel:.2f}"
        )

    if len(words) > guard.max_words:
        return GuardResult(VERY_LONG, f"{len(words)} words > {guard.max_words}")

    if _echoes(text, question, guard):
        return GuardResult(ECHOES_QUESTION, "repeats the question")

    if _copies(text, expected_points, guard):
        return GuardResult(COPY_PASTE, "pastes grading points")

    shared = _shared_with_question(text, question, guard)
    if shared >= guard.min_shared_words:
        return GuardResult(VALID, f"{shared} content word(s) shared with the question")

    return GuardResult(NEEDS_CHECK, "rules inconclusive, no topical overlap")


def llm_check(
    llm: LLMClient,
    *,
    question: str,
    answer: str,
    topic: str,
    guard: GuardConfig,
) -> str:
    """Small LLM verdict: ``valid`` or ``off_topic``. Never raises.

    Runs only when the rules were inconclusive. On any failure the reply is
    assumed valid - the guard may miss an off-topic answer, but it can never
    reject a real one.
    """
    values = {
        "mode": "input_guard",
        "question": question,
        "answer": truncate(answer, guard.max_chars_for_llm_check),
        "topic": topic,
    }
    try:
        reply = llm.complete(
            render_prompt(load_prompt("input_guard_v1.md"), values), variables=values
        ).text.strip()
    except Exception as exc:  # noqa: BLE001 - a classifier never kills a turn
        logger.warning("Input-guard LLM check failed (%s); assuming valid", exc)
        return VALID
    first = reply.lower().split()[0].strip(".,!?\"'").replace("-", "_") if reply else ""
    if first == OFF_TOPIC:
        return OFF_TOPIC
    if first != VALID:
        logger.warning("Input-guard LLM replied %r; assuming valid", reply[:80])
    return VALID
