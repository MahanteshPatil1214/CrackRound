"""Question bank: validation, uniqueness, coverage and selection (Task 1)."""
from __future__ import annotations

import pytest

from tools.question_bank import QuestionBank, get_questions, load_bank

ALL_LEVELS = ("fresher", "junior", "mid")
ALL_DIFFICULTIES = ("easy", "medium", "hard")
ALL_ROLES = ("backend", "frontend")


def test_bank_loads_and_validates() -> None:
    """The shipped YAML parses into a valid QuestionBank (Pydantic)."""
    bank = load_bank()

    assert isinstance(bank, QuestionBank)
    assert len(bank.questions) == 40


def test_no_duplicate_ids() -> None:
    """Every question id is unique - exclusion tracking depends on it."""
    bank = load_bank()
    ids = [q.id for q in bank.questions]

    assert len(ids) == len(set(ids))


def test_role_split_is_20_and_20() -> None:
    """About 20 backend and 20 frontend questions."""
    bank = load_bank()
    counts = {role: sum(1 for q in bank.questions if q.role == role) for role in ALL_ROLES}

    assert counts == {"backend": 20, "frontend": 20}


@pytest.mark.parametrize("role", ALL_ROLES)
@pytest.mark.parametrize("level", ALL_LEVELS)
@pytest.mark.parametrize("difficulty", ALL_DIFFICULTIES)
def test_every_slot_has_at_least_one_question(role: str, level: str, difficulty: str) -> None:
    """All 9 (level, difficulty) combos exist for both roles."""
    matches = get_questions(role=role, level=level, difficulty=difficulty)

    assert matches, f"no {role}/{level}/{difficulty} question in the bank"


@pytest.mark.parametrize("role", ALL_ROLES)
def test_expected_points_are_three_to_five(role: str) -> None:
    """Each question carries 3-5 short grading points."""
    bank = load_bank()
    for question in (q for q in bank.questions if q.role == role):
        assert 3 <= len(question.expected_points) <= 5, question.id
        assert all(3 <= len(p.split()) <= 9 for p in question.expected_points), question.id


def test_get_questions_filters_by_topic() -> None:
    """Topic filtering narrows the slot to that topic only."""
    matches = get_questions(role="backend", level="junior", difficulty="medium",
                            topic="programming_fundamentals")

    assert matches
    assert all(q.topic == "programming_fundamentals" for q in matches)
    assert all(q.role == "backend" and q.level == "junior"
               and q.difficulty == "medium" for q in matches)


def test_get_questions_excludes_asked_ids() -> None:
    """exclude_ids removes already-asked questions from the selection."""
    slot = get_questions(role="backend", level="junior", difficulty="medium")
    assert len(slot) >= 2

    first, *rest = slot
    remaining = get_questions(role="backend", level="junior", difficulty="medium",
                              exclude_ids={first.id})

    assert first.id not in {q.id for q in remaining}
    assert {q.id for q in remaining} == {q.id for q in rest}


def test_exhausted_slot_returns_empty_list() -> None:
    """Excluding every question of a slot yields [] - the ask node generates."""
    slot = get_questions(role="backend", level="mid", difficulty="easy")
    assert slot  # at least one exists to exhaust

    remaining = get_questions(role="backend", level="mid", difficulty="easy",
                              exclude_ids={q.id for q in slot})

    assert remaining == []


def test_unknown_slot_returns_empty_list() -> None:
    """A combination with no questions returns [] instead of raising."""
    assert get_questions(role="backend", level="mid", difficulty="easy",
                         topic="nonexistent_topic") == []


def test_selection_is_case_insensitive_and_trimmed() -> None:
    """Callers may pass ' Backend ', 'JUNIOR', etc."""
    canonical = get_questions(role="backend", level="junior", difficulty="medium")
    sloppy = get_questions(role="  Backend ", level="JUNIOR", difficulty=" Medium")

    assert [q.id for q in canonical] == [q.id for q in sloppy]
