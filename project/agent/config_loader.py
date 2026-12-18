"""Typed loaders for config/levels.yaml and config/interview.yaml (Day 2).

Every level/difficulty description and every threshold lives in YAML; this
module is the only place that reads those files, and it validates them with
Pydantic so a typo fails at startup instead of mid-interview.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from llm.client import PROJECT_ROOT

LEVELS_PATH = PROJECT_ROOT / "config" / "levels.yaml"
INTERVIEW_PATH = PROJECT_ROOT / "config" / "interview.yaml"


class LevelConfig(BaseModel):
    """One level band: who the candidate is and how to question them."""

    description: str
    meaning: str
    question_style: str
    focus: str


class DifficultyConfig(BaseModel):
    """One difficulty step: what it changes inside the level band."""

    meaning: str
    depth: str
    expected_reasoning: str
    edge_cases: str


class FollowUpConfig(BaseModel):
    """Thresholds for the decide node's follow-up rules and type selection."""

    max_per_topic: int = Field(ge=1)
    min_topic_score: float = Field(gt=0, le=5)
    probe_min_correctness: int = Field(ge=1, le=5)
    correct_gently_max_correctness: int = Field(ge=1, le=5)
    clarify_max_words: int = Field(ge=1)
    link_ngram: int = Field(ge=2)
    # Day 6: the offline follow-up quotes at most this many words of the
    # candidate's answer, so the deterministic template stays under the
    # linter's too_long cap (config/quality.yaml max_words).
    quote_max_words: int = Field(ge=1)


class AnswerConfig(BaseModel):
    """How candidate answers are truncated and recognised as "I don't know"."""

    max_chars_for_evaluator: int = Field(ge=100)
    max_chars_for_context: int = Field(ge=50)
    unknown_patterns: list[str] = Field(min_length=1)
    unknown_max_words: int = Field(ge=1)

    @field_validator("unknown_patterns")
    @classmethod
    def _patterns_lower_nonempty(cls, value: list[str]) -> list[str]:
        """Patterns are matched lower-cased; reject blanks."""
        cleaned = [p.strip().lower() for p in value if p.strip()]
        if not cleaned:
            raise ValueError("unknown_patterns must contain at least one non-blank pattern")
        return cleaned


class DifficultyControllerConfig(BaseModel):
    """Day 4: thresholds for the rule-based difficulty controller."""

    step_up_threshold: float = Field(gt=0, le=5)
    step_down_threshold: float = Field(gt=0, le=5)
    window: int = Field(ge=1)
    cooldown_turns: int = Field(ge=0)
    extreme_low: float = Field(gt=0, le=5)
    extreme_high: float = Field(gt=0, le=5)

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> "DifficultyControllerConfig":
        """Step down must sit below step up, and the extremes must bracket them."""
        if self.step_down_threshold >= self.step_up_threshold:
            raise ValueError("step_down_threshold must be below step_up_threshold")
        if not self.extreme_low <= self.step_down_threshold:
            raise ValueError("extreme_low must be at or below step_down_threshold")
        if not self.extreme_high >= self.step_up_threshold:
            raise ValueError("extreme_high must be at or above step_up_threshold")
        return self


class EndConfig(BaseModel):
    """Day 6: when the interview ends and how the one closing line reads."""

    max_minutes: int = Field(ge=1)
    max_skips: int = Field(ge=1)
    closing_line: str = Field(min_length=1)
    # Reasons filled into closing_line for the exits that never reach decide.
    quit_reason: str = Field(min_length=1)
    crash_reason: str = Field(min_length=1)
    # One line for input lost at the menu (interview never started).
    menu_abort_line: str = Field(min_length=1)

    @field_validator("closing_line", "quit_reason", "crash_reason",
                     "menu_abort_line")
    @classmethod
    def _single_nonblank_line(cls, value: str) -> str:
        """Every closing-line phrase is printed as one line; reject blanks."""
        cleaned = value.strip()
        if not cleaned or "\n" in cleaned or "\r" in cleaned:
            raise ValueError("closing_line phrases must be single non-blank lines")
        return cleaned


class InterviewConfig(BaseModel):
    """Everything the decide/evaluate nodes need, from config/interview.yaml."""

    max_main_questions: int = Field(ge=1)
    pass_score: float = Field(gt=0, le=5)
    difficulty: DifficultyControllerConfig
    weak_topic_threshold: float = Field(gt=0, le=5)
    max_hints_per_question: int = Field(ge=0)
    follow_up: FollowUpConfig
    answers: AnswerConfig
    end: EndConfig


class LevelsFile(BaseModel):
    """Shape of config/levels.yaml."""

    levels: dict[str, LevelConfig]
    difficulties: dict[str, DifficultyConfig]
    topics: dict[str, dict[str, str]]

    @field_validator("levels", "difficulties")
    @classmethod
    def _non_empty(cls, value: dict) -> dict:
        """At least one level/difficulty must be defined."""
        if not value:
            raise ValueError("levels/difficulties must not be empty")
        return value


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
def load_levels(path: str = str(LEVELS_PATH)) -> LevelsFile:
    """Load and validate levels.yaml once per process (cached)."""
    return LevelsFile(**_read_yaml(Path(path)))


@lru_cache(maxsize=1)
def load_interview(path: str = str(INTERVIEW_PATH)) -> InterviewConfig:
    """Load and validate interview.yaml once per process (cached)."""
    data = _read_yaml(Path(path))
    if "interview" not in data:
        raise ValueError(f"{path}: missing top-level 'interview' section")
    return InterviewConfig(**data["interview"])
