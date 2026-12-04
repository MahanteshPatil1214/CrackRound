"""Tests for the rubric loader and formatter."""
from __future__ import annotations

import pytest

from agent.rubric_loader import format_rubric_for_prompt, get_criteria_names, load_rubric


def test_load_technical_concept_rubric():
    """The technical_concept rubric loads and has the expected structure."""
    rubric = load_rubric("technical_concept")
    assert rubric["rubric_type"] == "technical_concept"
    assert "criteria" in rubric
    expected = {"correctness", "depth", "examples", "clarity"}
    assert set(rubric["criteria"].keys()) == expected


def test_each_criterion_has_five_scores():
    """Every criterion must define scores for 1 through 5."""
    rubric = load_rubric("technical_concept")
    for name, criterion in rubric["criteria"].items():
        scores = criterion["scores"]
        assert set(scores.keys()) == {1, 2, 3, 4, 5}, (
            f"Criterion {name!r} must have scores 1-5, got {sorted(scores.keys())}"
        )
        for val in scores.values():
            assert isinstance(val, str) and len(val) > 10, (
                f"Score definition for {name!r} should be a descriptive string"
            )


def test_format_rubric_for_prompt():
    """Formatted rubric contains all criterion names and score levels."""
    rubric = load_rubric("technical_concept")
    text = format_rubric_for_prompt(rubric)
    for name in ("correctness", "depth", "examples", "clarity"):
        assert f"### {name}" in text
    # All 5 score levels should appear for each criterion.
    assert text.count("1:") >= 4
    assert text.count("5:") >= 4


def test_get_criteria_names():
    """get_criteria_names returns names in rubric order."""
    rubric = load_rubric("technical_concept")
    names = get_criteria_names(rubric)
    assert names == ["correctness", "depth", "examples", "clarity"]


def test_load_rubric_missing():
    """Loading a nonexistent rubric raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_rubric("nonexistent_rubric_xyz")


# --- Behavioral rubric tests ---


def test_load_behavioral_rubric():
    """The behavioral rubric loads and has the expected structure."""
    rubric = load_rubric("behavioral")
    assert rubric["rubric_type"] == "behavioral"
    assert "criteria" in rubric
    expected = {"structure", "ownership", "specificity"}
    assert set(rubric["criteria"].keys()) == expected


def test_behavioral_criterion_has_five_scores():
    """Every behavioral criterion must define scores for 1 through 5."""
    rubric = load_rubric("behavioral")
    for name, criterion in rubric["criteria"].items():
        scores = criterion["scores"]
        assert set(scores.keys()) == {1, 2, 3, 4, 5}, (
            f"Criterion {name!r} must have scores 1-5, got {sorted(scores.keys())}"
        )
        for val in scores.values():
            assert isinstance(val, str) and len(val) > 10, (
                f"Score definition for {name!r} should be a descriptive string"
            )


def test_behavioral_format_rubric_for_prompt():
    """Formatted behavioral rubric contains all criterion names."""
    rubric = load_rubric("behavioral")
    text = format_rubric_for_prompt(rubric)
    for name in ("structure", "ownership", "specificity"):
        assert f"### {name}" in text


def test_behavioral_get_criteria_names():
    """get_criteria_names returns behavioral criteria in rubric order."""
    rubric = load_rubric("behavioral")
    names = get_criteria_names(rubric)
    assert names == ["structure", "ownership", "specificity"]
