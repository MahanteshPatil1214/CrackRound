"""Interviewer-message linter (Day 6): flag messages that break v2 rules.

Checks every interviewer line against config/quality.yaml - no thresholds
or phrase lists live in this file. Four rules:

- ``generic_praise``  - flattery instead of a neutral acknowledgement
- ``multiple_questions`` - more than one question in a single message
- ``too_long``        - more than ``max_words`` words for a chat line
- ``answer_leak``     - the message gives the full answer away

``lint_message`` checks one string; ``lint_session`` checks the messages of
a saved transcript. The module is also a CLI::

    python -m tools.quality_checks logs/transcripts/session_....json
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from llm.client import PROJECT_ROOT

QUALITY_PATH = PROJECT_ROOT / "config" / "quality.yaml"


class QualityConfig(BaseModel):
    """Thresholds and phrase lists for the interviewer-message linter."""

    max_words: int = Field(ge=1)
    max_questions: int = Field(ge=1)
    praise_phrases: list[str] = Field(min_length=1)
    answer_leak_phrases: list[str] = Field(min_length=1)

    @field_validator("praise_phrases", "answer_leak_phrases")
    @classmethod
    def _phrases_lower_nonempty(cls, value: list[str]) -> list[str]:
        """Phrases match lower-cased text; reject blanks and de-duplicate."""
        cleaned = list(dict.fromkeys(p.strip().lower() for p in value if p.strip()))
        if not cleaned:
            raise ValueError("phrase lists must contain at least one non-blank entry")
        return cleaned


@dataclass(frozen=True)
class Violation:
    """One rule broken by one message."""

    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.detail}"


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
def load_quality(path: str = str(QUALITY_PATH)) -> QualityConfig:
    """Load and validate quality.yaml once per process (cached)."""
    data = _read_yaml(Path(path))
    if "quality" not in data:
        raise ValueError(f"{path}: missing top-level 'quality' section")
    return QualityConfig(**data["quality"])


def lint_message(text: str, config: QualityConfig | None = None) -> list[Violation]:
    """Lint one interviewer message; empty list means it passes."""
    cfg = config or load_quality()
    stripped = (text or "").strip()
    if not stripped:
        return []

    violations: list[Violation] = []
    lowered = stripped.lower()

    for phrase in cfg.praise_phrases:
        if phrase in lowered:
            violations.append(Violation("generic_praise", f"'{phrase}'"))
            break  # one finding per rule is enough

    question_marks = stripped.count("?")
    if question_marks > cfg.max_questions:
        violations.append(
            Violation(
                "multiple_questions",
                f"{question_marks} question marks (max {cfg.max_questions})",
            )
        )

    words = len(stripped.split())
    if words > cfg.max_words:
        violations.append(
            Violation("too_long", f"{words} words (max {cfg.max_words})")
        )

    for phrase in cfg.answer_leak_phrases:
        if phrase in lowered:
            violations.append(Violation("answer_leak", f"'{phrase}'"))
            break

    return violations


def lint_session(
    messages: list[dict], config: QualityConfig | None = None
) -> list[dict]:
    """Lint every message of a transcript; return only the offenders.

    Each transcript message is ``{"kind": ..., "text": ...}`` (see
    agent/transcript.py). The result is JSON-ready for quality reports:
    ``[{"index": 1, "kind": "question", "violations": ["too_long: ..."]}]``.
    """
    cfg = config or load_quality()
    findings: list[dict] = []
    for index, message in enumerate(messages, 1):
        violations = lint_message(str(message.get("text", "")), cfg)
        if violations:
            findings.append(
                {
                    "index": index,
                    "kind": message.get("kind", ""),
                    "violations": [str(v) for v in violations],
                }
            )
    return findings


def main(argv: list[str] | None = None) -> int:
    """CLI: lint the ``messages`` of one transcript JSON file."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m tools.quality_checks <transcript.json>")
        return 2
    path = Path(args[0])
    data = json.loads(path.read_text(encoding="utf-8"))
    findings = lint_session(data.get("messages", []))
    for finding in findings:
        print(f"message {finding['index']} ({finding['kind']}):")
        for violation in finding["violations"]:
            print(f"  - {violation}")
    total = len(data.get("messages", []))
    print(f"{len(findings)}/{total} messages with violations")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
