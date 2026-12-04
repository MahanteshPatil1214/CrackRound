"""Typed config loaders: levels.yaml and interview.yaml (Task 2)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.config_loader import (
    InterviewConfig,
    LevelsFile,
    load_interview,
    load_levels,
)


def test_levels_load_and_have_required_fields() -> None:
    """All three levels carry description, meaning, question_style and focus."""
    levels = load_levels()

    assert isinstance(levels, LevelsFile)
    assert set(levels.levels) == {"fresher", "junior", "mid"}
    for cfg in levels.levels.values():
        assert cfg.description.strip()
        assert cfg.question_style.strip()
        assert cfg.meaning.strip()
        assert cfg.focus.strip()


def test_difficulties_explain_what_they_change() -> None:
    """easy/medium/hard each define depth, expected_reasoning and edge_cases."""
    levels = load_levels()

    assert set(levels.difficulties) == {"easy", "medium", "hard"}
    for cfg in levels.difficulties.values():
        assert cfg.depth.strip()
        assert cfg.expected_reasoning.strip()
        assert cfg.edge_cases.strip()


def test_topics_cover_both_roles_and_all_plan_slugs() -> None:
    """Every planned topic slug has a scope string for its role."""
    levels = load_levels()

    backend_plan = ["programming_fundamentals", "data_structures", "databases_sql",
                    "rest_apis", "system_design_basics"]
    frontend_plan = ["javascript_basics", "dom_events", "css_layout",
                     "async_javascript", "react_basics"]
    for slug in backend_plan:
        assert levels.topics["backend"][slug].strip(), slug
    for slug in frontend_plan:
        assert levels.topics["frontend"][slug].strip(), slug


def test_interview_config_loads_with_defaults_from_yaml() -> None:
    """The shipped interview.yaml validates into InterviewConfig."""
    config = load_interview()

    assert isinstance(config, InterviewConfig)
    assert config.max_main_questions == 5
    assert config.pass_score == 3.0
    assert config.follow_up.max_per_topic == 1
    assert config.follow_up.link_ngram >= 2
    assert config.answers.unknown_patterns  # non-empty after validation


def test_thresholds_come_from_yaml_not_python() -> None:
    """The decide/follow-up thresholds all live in config/interview.yaml."""
    config = load_interview()

    assert 1 <= config.follow_up.probe_min_correctness <= 5
    assert 1 <= config.follow_up.correct_gently_max_correctness <= 5
    assert config.follow_up.min_topic_score == config.pass_score  # consistent
    assert config.answers.max_chars_for_evaluator >= config.answers.max_chars_for_context


def test_missing_file_raises_file_not_found(tmp_path) -> None:
    """A missing config file fails fast with the path in the message."""
    from agent.config_loader import load_levels as loader

    loader.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="Config not found"):
            loader(str(tmp_path / "absent.yaml"))
    finally:
        loader.cache_clear()  # keep the process-wide cache clean


def test_non_mapping_yaml_rejected(tmp_path) -> None:
    """A config file containing a list instead of a mapping is rejected."""
    from agent.config_loader import load_interview as loader

    bad = tmp_path / "interview.yaml"
    bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
    loader.cache_clear()
    try:
        with pytest.raises(ValueError, match="YAML mapping"):
            loader(str(bad))
    finally:
        loader.cache_clear()


def test_missing_thresholds_rejected(tmp_path) -> None:
    """An interview.yaml without the required sections fails validation."""
    from agent.config_loader import load_interview as loader

    bad = tmp_path / "interview.yaml"
    bad.write_text("interview:\n  max_main_questions: 5\n  pass_score: 3.0\n",
                   encoding="utf-8")
    loader.cache_clear()
    try:
        with pytest.raises(ValidationError):
            loader(str(bad))
    finally:
        loader.cache_clear()


def test_out_of_range_threshold_rejected(tmp_path) -> None:
    """A pass_score outside 1..5 is caught by the Pydantic constraints."""
    from agent.config_loader import load_interview as loader

    bad = tmp_path / "interview.yaml"
    bad.write_text(
        "interview:\n"
        "  max_main_questions: 5\n"
        "  pass_score: 9.0\n"
        "  follow_up:\n"
        "    max_per_topic: 1\n"
        "    min_topic_score: 3.0\n"
        "    probe_min_correctness: 4\n"
        "    correct_gently_max_correctness: 2\n"
        "    clarify_max_words: 12\n"
        "    link_ngram: 3\n"
        "  answers:\n"
        "    max_chars_for_evaluator: 4000\n"
        "    max_chars_for_context: 600\n"
        "    unknown_patterns: [\"idk\"]\n"
        "    unknown_max_words: 8\n",
        encoding="utf-8",
    )
    loader.cache_clear()
    try:
        with pytest.raises(ValidationError, match="pass_score"):
            loader(str(bad))
    finally:
        loader.cache_clear()
