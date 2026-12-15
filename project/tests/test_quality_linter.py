"""Interviewer-message linter (Day 6): all four rules off config/quality.yaml."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm.client import LLMResult, LLMUsage
from tools.quality_checks import (
    QualityConfig,
    lint_message,
    lint_session,
    load_quality,
    main,
    regenerate_once,
)


def _rules(text: str, config: QualityConfig | None = None) -> set[str]:
    """Convenience: the set of rule names a message trips."""
    return {violation.rule for violation in lint_message(text, config)}


# --- config -----------------------------------------------------------------


def test_shipped_quality_yaml_validates() -> None:
    """config/quality.yaml loads with thresholds and both phrase lists."""
    config = load_quality()

    assert isinstance(config, QualityConfig)
    assert config.max_words >= 1
    assert config.max_questions == 1  # v2: one question per message
    assert config.praise_phrases and config.answer_leak_phrases
    # phrases are stored lower-cased so matching is case-insensitive
    assert all(p == p.lower() for p in config.praise_phrases)
    assert all(p == p.lower() for p in config.answer_leak_phrases)


def test_empty_phrase_list_is_rejected(tmp_path: Path) -> None:
    """A quality.yaml with only blank praise phrases fails validation."""
    path = tmp_path / "quality.yaml"
    path.write_text(
        "quality:\n"
        "  max_words: 50\n"
        "  max_questions: 1\n"
        "  praise_phrases: ['  ']\n"
        "  answer_leak_phrases: ['the answer is']\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_quality(str(path))


def test_missing_quality_section_is_rejected(tmp_path: Path) -> None:
    """A YAML file without a top-level 'quality' key fails loudly."""
    path = tmp_path / "quality.yaml"
    path.write_text("interview: {max_words: 50}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="quality"):
        load_quality(str(path))


# --- rules ------------------------------------------------------------------


def test_clean_question_has_no_violations() -> None:
    """A neutral single question passes every rule."""
    assert lint_message(
        "What happens to an in-memory cache when the pod restarts?"
    ) == []


def test_generic_praise_is_flagged() -> None:
    """Flattery trips generic_praise, case-insensitively."""
    assert _rules("Great job! You explained that really well.") == {
        "generic_praise"
    }
    assert _rules("WELL DONE on that answer.") == {"generic_praise"}


def test_more_than_one_question_is_flagged() -> None:
    """Two question marks in one message trip multiple_questions."""
    violations = lint_message(
        "How does a hash map handle collisions? And what is open addressing?"
    )
    assert "multiple_questions" in {v.rule for v in violations}
    # a single question with a question mark inside stays clean
    assert _rules("Do you know what CAP means?") == set()


def test_over_long_message_is_flagged() -> None:
    """A message beyond max_words trips too_long - the bound comes from YAML."""
    config = load_quality()
    short = " ".join(["word"] * config.max_words)
    long = " ".join(["word"] * (config.max_words + 1))

    assert _rules(short, config) == set()
    assert _rules(long, config) == {"too_long"}


def test_answer_leak_is_flagged() -> None:
    """Handing over the full answer trips answer_leak."""
    assert _rules("The answer is that you should shard by tenant.") == {
        "answer_leak"
    }


def test_one_message_can_trip_several_rules() -> None:
    """Violations accumulate; each rule reports at most once."""
    config = load_quality()
    text = (
        "Great job! What is a deadlock? And how do you avoid it? "
        + " ".join(["x"] * (config.max_words + 5))
        + " The answer is lock ordering."
    )
    rules = _rules(text, config)

    assert rules == {"generic_praise", "multiple_questions", "too_long", "answer_leak"}


def test_blank_message_passes() -> None:
    """There is nothing to lint in an empty string."""
    assert lint_message("") == []
    assert lint_message("   ") == []


# --- sessions / CLI ---------------------------------------------------------


def test_lint_session_reports_offenders_with_index_and_kind() -> None:
    """Only violating messages appear, with their 1-based index and kind."""
    findings = lint_session(
        [
            {"kind": "question", "text": "What is a race condition?"},
            {"kind": "hint", "text": "Great job, keep it up!"},
            {"kind": "neutral", "text": "Noted."},
        ]
    )

    assert len(findings) == 1
    assert findings[0]["index"] == 2
    assert findings[0]["kind"] == "hint"
    assert findings[0]["violations"] == ["generic_praise: 'great job'"]
    json.dumps(findings)  # JSON-ready for docs/day6_quality_report.md


def test_cli_on_transcript_returns_zero_when_clean(tmp_path: Path) -> None:
    """The CLI exits 0 with no findings on a clean transcript."""
    path = tmp_path / "clean.json"
    path.write_text(
        json.dumps({"messages": [{"kind": "question", "text": "What is REST?"}]}),
        encoding="utf-8",
    )
    assert main([str(path)]) == 0


def test_cli_on_transcript_returns_one_when_dirty(tmp_path: Path) -> None:
    """The CLI exits 1 when any message has a violation."""
    path = tmp_path / "dirty.json"
    path.write_text(
        json.dumps({"messages": [{"kind": "hint", "text": "Great job!"}]}),
        encoding="utf-8",
    )
    assert main([str(path)]) == 1


def test_cli_requires_exactly_one_file() -> None:
    """No file (or too many) prints usage and exits 2."""
    assert main([]) == 2


# --- regenerate_once (shared by ask, follow-up and hint) --------------------


class _ScriptedLLM:
    """Returns canned texts (or raises) in order; records every call."""

    def __init__(self, texts: list) -> None:
        self.texts = list(texts)
        self.calls: list[dict] = []

    def complete(self, prompt: str, variables: dict | None = None) -> LLMResult:
        self.calls.append({"prompt": prompt, "variables": dict(variables or {})})
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        if isinstance(text, Exception):
            raise text
        return LLMResult(
            text=text,
            usage=LLMUsage(model="scripted", prompt_tokens=0, completion_tokens=0),
        )


def test_regenerate_once_returns_a_clean_message_without_extra_calls() -> None:
    """A message that passes the linter is returned untouched - zero calls."""
    llm = _ScriptedLLM(["What is a race condition?"])

    out = regenerate_once(llm, "PROMPT", {"mode": "opening"}, "What is a race condition?")

    assert out == "What is a race condition?"
    assert llm.calls == []


def test_regenerate_once_asks_again_with_the_violations() -> None:
    """A flagged message gets exactly one retry that names the violations."""
    flagged = "Great job! Want to go deeper?"
    llm = _ScriptedLLM(["What is a race condition?"])  # the retry's reply

    out = regenerate_once(llm, "PROMPT", {"mode": "follow-up"}, flagged)

    assert out == "What is a race condition?"
    assert len(llm.calls) == 1
    assert llm.calls[0]["prompt"].startswith("PROMPT")
    assert "rejected by a quality check" in llm.calls[0]["prompt"]
    assert "generic_praise" in llm.calls[0]["prompt"]
    assert llm.calls[0]["variables"]["mode"] == "follow-up"


def test_regenerate_once_never_asks_twice(caplog) -> None:
    """Regenerate ONCE: a still-flagged second attempt is accepted, not re-asked."""
    llm = _ScriptedLLM(["Excellent work!"])  # the retry's reply - still flagged

    with caplog.at_level(logging.WARNING, logger="tools.quality_checks"):
        out = regenerate_once(llm, "P", {}, "Great job!")

    assert out == "Excellent work!"
    assert len(llm.calls) == 1
    assert "still flagged" in caplog.text


def test_regenerate_once_keeps_the_first_attempt_when_the_retry_fails() -> None:
    """A provider error during the retry keeps the original message."""
    llm = _ScriptedLLM([ConnectionError("provider down")])

    out = regenerate_once(llm, "P", {}, "Great job!")

    assert out == "Great job!"
    assert len(llm.calls) == 1


def test_regenerate_once_survives_a_broken_linter(monkeypatch) -> None:
    """A linter failure never costs the message and never calls the LLM."""

    def boom(text: str) -> list:
        raise RuntimeError("config unreadable")

    monkeypatch.setattr("tools.quality_checks.lint_message", boom)
    llm = _ScriptedLLM(["What is a race condition?"])

    assert regenerate_once(llm, "P", {}, "Great job!") == "Great job!"
    assert llm.calls == []
