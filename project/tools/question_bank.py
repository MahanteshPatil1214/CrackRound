"""Question bank: load and query config/question_bank.yaml (Day 2).

Every question validates through Pydantic at load time, so a typo in the
YAML fails fast with a clear error instead of surfacing mid-interview.
``get_questions`` is the only selection API the ask node uses.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from llm.client import PROJECT_ROOT

BANK_PATH = PROJECT_ROOT / "config" / "question_bank.yaml"

Role = Literal["backend", "frontend"]
Level = Literal["fresher", "junior", "mid"]
Difficulty = Literal["easy", "medium", "hard"]


class Question(BaseModel):
    """One bank question with the points a good answer covers."""

    id: str = Field(min_length=1)
    role: Role
    level: Level
    difficulty: Difficulty
    topic: str = Field(min_length=1)
    text: str = Field(min_length=1)
    expected_points: list[str] = Field(min_length=3, max_length=5)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        """Question text must be a real sentence, not whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned

    @field_validator("expected_points")
    @classmethod
    def _points_not_blank(cls, value: list[str]) -> list[str]:
        """Each grading point must be a non-empty short phrase."""
        cleaned = [p.strip() for p in value]
        if any(not p for p in cleaned):
            raise ValueError("expected_points must not contain blank entries")
        return cleaned


class QuestionBank(BaseModel):
    """Shape of config/question_bank.yaml."""

    version: str
    description: str = ""
    questions: list[Question] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_unique(self) -> "QuestionBank":
        """Duplicate ids would break exclusion tracking and analytics."""
        seen: set[str] = set()
        for question in self.questions:
            if question.id in seen:
                raise ValueError(f"duplicate question id: {question.id}")
            seen.add(question.id)
        return self


def _read_yaml(path: Path) -> dict:
    """Load one YAML file or fail with a path-specific error."""
    if not path.is_file():
        raise FileNotFoundError(f"Question bank not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Question bank must be a YAML mapping: {path}")
    return data


@lru_cache(maxsize=1)
def load_bank(path: str = str(BANK_PATH)) -> QuestionBank:
    """Load and validate the whole bank once per process (cached)."""
    return QuestionBank(**_read_yaml(Path(path)))


def get_questions(
    role: str,
    level: str,
    difficulty: str,
    topic: str | None = None,
    exclude_ids: set[str] | None = None,
) -> list[Question]:
    """Bank questions matching role/level/difficulty, optionally by topic.

    ``exclude_ids`` removes already-asked questions (empty result means the
    caller should generate one with the LLM). Order is file order, which is
    stable, so selection is deterministic.
    """
    bank = load_bank()
    excluded = exclude_ids or set()
    return [
        q
        for q in bank.questions
        if q.role == role.strip().lower()
        and q.level == level.strip().lower()
        and q.difficulty == difficulty.strip().lower()
        and (topic is None or q.topic == topic.strip().lower())
        and q.id not in excluded
    ]
