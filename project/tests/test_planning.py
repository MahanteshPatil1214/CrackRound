"""Plan rules (Day 3): validate_plan rejects bad plans, build_default_plan makes good ones.

Every rule the prompt asks the planner to follow is re-checked here in code,
so a rule can never depend on the model behaving itself.
"""
from __future__ import annotations

import pytest

from agent.mock_resume_analyzer import MOCK_ANALYSIS
from agent.planning import (
    InterviewPlan,
    PlanItem,
    build_default_plan,
    validate_plan,
)

CORE_TOPICS = [
    "programming_fundamentals",
    "data_structures",
    "databases_sql",
    "rest_apis",
    "system_design_basics",
]
RESUME = MOCK_ANALYSIS


def _item(
    topic: str,
    kind: str = "core_topic",
    *,
    source: str = "default",
    difficulty: str = "medium",
    max_followups: int = 1,
    project_ref: str | None = None,
) -> PlanItem:
    """One plan item with the common fields filled in."""
    return PlanItem(
        topic=topic,
        kind=kind,  # type: ignore[arg-type]
        source=source,  # type: ignore[arg-type]
        target_difficulty=difficulty,  # type: ignore[arg-type]
        max_followups=max_followups,
        project_ref=project_ref,
    )


def _valid_items() -> list[PlanItem]:
    """A rule-abiding five-item backend plan (warm-up first, then medium)."""
    return [
        _item("programming_fundamentals", "warmup", difficulty="easy"),
        _item("data_structures"),
        _item("databases_sql"),
        _item("rest_apis"),
        _item("system_design_basics"),
    ]


def _plan(items: list[PlanItem], total: int = 5) -> InterviewPlan:
    return InterviewPlan(items=items, total_questions=total, rationale="test rationale")


def _errors(
    plan: InterviewPlan,
    *,
    resume=None,
    role: str = "backend",
    difficulty: str = "medium",
    expected_total: int = 5,
    followup_cap: int = 1,
) -> list[str]:
    return validate_plan(
        plan,
        resume=resume,
        role=role,
        difficulty=difficulty,
        known_topics=set(CORE_TOPICS),
        expected_total=expected_total,
        followup_cap=followup_cap,
    )


# --- the happy path -------------------------------------------------------


def test_the_valid_plan_has_no_errors() -> None:
    assert _errors(_plan(_valid_items())) == []


def test_default_plan_without_resume_follows_every_rule() -> None:
    plan = build_default_plan(
        role="backend",
        level="junior",
        difficulty="medium",
        core_topics=CORE_TOPICS,
        resume=None,
        total_questions=5,
        followup_cap=1,
    )

    assert _errors(plan, resume=None) == []
    assert plan.items[0].kind == "warmup"
    assert plan.items[0].target_difficulty == "easy"
    assert len(plan.items) == plan.total_questions == 5
    assert plan.rationale.strip()


def test_default_plan_with_resume_uses_only_real_projects() -> None:
    plan = build_default_plan(
        role="backend",
        level="fresher",
        difficulty="medium",
        core_topics=CORE_TOPICS,
        resume=RESUME,
        total_questions=5,
        followup_cap=1,
    )

    assert _errors(plan, resume=RESUME) == []
    projects = [i for i in plan.items if i.kind == "resume_project"]
    assert projects, "a resume with projects must plan at least one project item"
    real_names = {p.name for p in RESUME.projects}
    assert {i.project_ref for i in projects} <= real_names
    # at least one core topic survives alongside the resume material
    assert any(i.kind == "core_topic" for i in plan.items)


# --- one rule per test ----------------------------------------------------


def test_rejects_a_plan_that_does_not_start_with_a_warmup() -> None:
    items = _valid_items()
    items[0] = _item("programming_fundamentals")

    errors = _errors(_plan(items))

    assert any("first item must be a warm-up" in e for e in errors)


def test_rejects_a_warmup_that_is_not_easy() -> None:
    items = _valid_items()
    items[0] = _item("programming_fundamentals", "warmup", difficulty="medium")

    errors = _errors(_plan(items))

    assert any("warm-up must be target_difficulty=easy" in e for e in errors)


def test_rejects_duplicate_topics() -> None:
    items = _valid_items()
    items[3] = _item("data_structures")

    errors = _errors(_plan(items))

    assert any("duplicate topic" in e for e in errors)


def test_rejects_the_wrong_length() -> None:
    errors = _errors(_plan(_valid_items()[:4], total=5))

    assert any("length 4" in e for e in errors)


def test_rejects_a_total_that_is_not_the_configured_count() -> None:
    errors = _errors(_plan(_valid_items(), total=5), expected_total=6)

    assert any("configured 6" in e for e in errors)


def test_rejects_an_invented_project() -> None:
    items = _valid_items()
    items[1] = _item("Expense Tracker API", "resume_project",
                     source="resume", project_ref="Expense Tracker API")
    items[2] = _item("Space Colony Sim", "resume_project",
                     source="resume", project_ref="Space Colony Sim")

    errors = _errors(_plan(items), resume=RESUME)

    assert any("invented project 'Space Colony Sim'" in e for e in errors)


def test_rejects_a_resume_without_a_project_item() -> None:
    errors = _errors(_plan(_valid_items()), resume=RESUME)

    assert any("no resume_project item planned" in e for e in errors)


def test_rejects_a_project_item_when_no_resume_was_given() -> None:
    items = _valid_items()
    items[1] = _item("Expense Tracker API", "resume_project",
                     source="resume", project_ref="Expense Tracker API")

    errors = _errors(_plan(items), resume=None)

    assert any("without a resume" in e for e in errors)


def test_rejects_a_skill_topic_that_is_not_on_the_resume() -> None:
    items = _valid_items()
    items[1] = _item("Rust", "skill_topic", source="resume")

    errors = _errors(_plan(items), resume=RESUME)

    assert any("not in resume skills/probe_topics" in e for e in errors)


def test_rejects_an_unknown_core_topic() -> None:
    items = _valid_items()
    items[2] = _item("quantum_computing")

    errors = _errors(_plan(items))

    assert any("not a known backend topic" in e for e in errors)


def test_rejects_a_difficulty_ramp_that_goes_down() -> None:
    items = _valid_items()
    items[2] = _item("databases_sql", difficulty="easy")

    errors = _errors(_plan(items))

    assert any("ramps down" in e for e in errors)


def test_rejects_a_difficulty_above_the_chosen_one() -> None:
    items = _valid_items()
    items[4] = _item("system_design_basics", difficulty="hard")

    errors = _errors(_plan(items), difficulty="medium")

    assert any("above the chosen difficulty" in e for e in errors)


def test_rejects_a_plan_that_never_reaches_the_chosen_difficulty() -> None:
    items = [
        _item("programming_fundamentals", "warmup", difficulty="easy"),
        _item("data_structures", difficulty="easy"),
        _item("databases_sql", difficulty="easy"),
        _item("rest_apis", difficulty="easy"),
        _item("system_design_basics", difficulty="easy"),
    ]

    errors = _errors(_plan(items), difficulty="medium")

    assert any("must end at difficulty 'medium'" in e for e in errors)


def test_rejects_more_followups_than_the_config_cap() -> None:
    items = _valid_items()
    items[1] = _item("data_structures", max_followups=3)

    errors = _errors(_plan(items), followup_cap=1)

    assert any("above the cap 1" in e for e in errors)


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_default_plan_ramps_to_every_configured_difficulty(difficulty: str) -> None:
    """Whatever difficulty the candidate picks, the plan reaches it and stops there."""
    plan = build_default_plan(
        role="backend",
        level="junior",
        difficulty=difficulty,
        core_topics=CORE_TOPICS,
        resume=None,
        total_questions=5,
        followup_cap=1,
    )

    assert _errors(plan, difficulty=difficulty) == []
    assert plan.items[0].target_difficulty == "easy"
    assert plan.items[-1].target_difficulty == difficulty
