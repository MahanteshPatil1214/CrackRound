"""Tests that the hand-made test set (evals/test_set_v1.json) is well-formed.

This validates the structure of the test data itself, not evaluator output.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

TEST_SET_PATH = Path(__file__).resolve().parents[1] / "evals" / "test_set_v1.json"


@pytest.fixture(scope="module")
def test_set() -> dict:
    with TEST_SET_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def test_has_15_pairs(test_set: dict):
    assert len(test_set["test_pairs"]) == 15


def test_quality_distribution(test_set: dict):
    """5 good, 5 average, 5 bad."""
    qualities = [p["quality"] for p in test_set["test_pairs"]]
    assert qualities.count("good") == 5
    assert qualities.count("average") == 5
    assert qualities.count("bad") == 5


def test_unique_ids(test_set: dict):
    ids = [p["id"] for p in test_set["test_pairs"]]
    assert len(ids) == len(set(ids)), "Duplicate IDs found"


def test_required_fields(test_set: dict):
    required = {"id", "quality", "level", "topic", "question", "answer", "expected_scores"}
    for pair in test_set["test_pairs"]:
        missing = required - set(pair.keys())
        assert not missing, f"Pair {pair.get('id', '?')} missing fields: {missing}"


def test_expected_scores_have_four_criteria(test_set: dict):
    expected_criteria = {"correctness", "depth", "examples", "clarity"}
    for pair in test_set["test_pairs"]:
        got = set(pair["expected_scores"].keys())
        assert got == expected_criteria, (
            f"Pair {pair['id']} has criteria {got}, expected {expected_criteria}"
        )


def test_expected_score_ranges_valid(test_set: dict):
    """Each expected score range is [low, high] with values in 1-5."""
    for pair in test_set["test_pairs"]:
        for criterion, score_range in pair["expected_scores"].items():
            assert len(score_range) == 2, (
                f"Pair {pair['id']} criterion {criterion}: range must be [low, high]"
            )
            low, high = score_range
            assert 1 <= low <= high <= 5, (
                f"Pair {pair['id']} criterion {criterion}: invalid range [{low}, {high}]"
            )


def test_answers_not_empty(test_set: dict):
    for pair in test_set["test_pairs"]:
        assert len(pair["answer"].strip()) > 0, f"Pair {pair['id']} has empty answer"
        assert len(pair["question"].strip()) > 0, f"Pair {pair['id']} has empty question"


def test_good_answers_longer_than_bad(test_set: dict):
    """Sanity check: good answers should generally be longer than bad ones."""
    good_lens = [
        len(p["answer"].split())
        for p in test_set["test_pairs"]
        if p["quality"] == "good"
    ]
    bad_lens = [
        len(p["answer"].split())
        for p in test_set["test_pairs"]
        if p["quality"] == "bad"
    ]
    avg_good = sum(good_lens) / len(good_lens)
    avg_bad = sum(bad_lens) / len(bad_lens)
    assert avg_good > avg_bad * 2, (
        f"Good answers (avg {avg_good:.0f} words) should be much longer "
        f"than bad answers (avg {avg_bad:.0f} words)"
    )
