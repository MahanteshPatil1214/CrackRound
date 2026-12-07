"""Graph (Day 3): resume text -> analysis -> resume plan -> real project questions.

Runs the whole loop with the mock analyzer and the mock evaluator, exactly
like an interview where the candidate handed over their resume.
"""
from __future__ import annotations

from pathlib import Path

from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from agent.mock_resume_analyzer import MOCK_ANALYSIS, load_resume_analyzer
from agent.resume_contract import ResumeAnalysis
from agent.state import InterviewState
from fakes import FakeLLMClient, run_scripted
from llm.client import PROJECT_ROOT

# Safe answer for the mock evaluator: average 3.0, correctness 3 -> no
# follow-up, so five answers finish the interview (see test_graph_e2e).
CLEAN_ANSWER = " ".join(["example"] * 15) + " x"
SAMPLE = Path(PROJECT_ROOT) / "data" / "sample_resumes" / "fresher_backend.json"


def _inputs(**overrides) -> dict:
    base = {
        "role": "backend",
        "level": "fresher",
        "difficulty": "medium",
        "user_id": "test_user",
        "session_id": "resume_session",
        "resume_summary": (
            "B.Tech CSE 2025. Built Expense Tracker API (FastAPI, PostgreSQL) "
            "and Campus Event Portal (Flask). Comfortable with Python and SQL."
        ),
    }
    base.update(overrides)
    return base


def _run(inputs: dict, answers: list[str]) -> tuple[dict, FakeLLMClient]:
    llm = FakeLLMClient()
    graph = build_graph(
        llm=llm,
        evaluator=MockEvaluator(),
        analyzer=load_resume_analyzer("mock"),
    )
    return run_scripted(graph, inputs, answers), llm


def _must_not_analyze(text: str) -> ResumeAnalysis:
    raise AssertionError(f"analyzer must not run for {text[:20]!r}")


def test_resume_text_is_analyzed_and_planned_into_the_session() -> None:
    """The analysis and the plan both survive into the final state."""
    final, _ = _run(_inputs(), [CLEAN_ANSWER] * 5)

    assert final["completed"] is True
    analysis = final["resume_analysis"]
    assert analysis is not None
    assert {p.name for p in analysis.projects} == {p.name for p in MOCK_ANALYSIS.projects}
    plan = final["interview_plan"]  # must survive the checkpoint round-trip
    assert plan is not None
    assert plan.items[0].kind == "warmup"
    assert any(item.kind == "resume_project" for item in plan.items)
    assert final["plan"] == plan.topics()


def test_at_least_one_question_asks_about_a_real_project() -> None:
    """Day-3 headline: the interview really asks about the candidate's project."""
    final, llm = _run(_inputs(), [CLEAN_ANSWER] * 5)

    project_names = [p.name for p in MOCK_ANALYSIS.projects]
    asked = [t.question for t in final["history"] if not t.is_follow_up]
    assert any(name in question for name in project_names for question in asked)
    project_turns = [
        t for t in final["history"] if t.question_id == "resume_project"
    ]
    assert project_turns, "the project turn should be recorded as such"
    assert 3 <= len(project_turns[0].expected_points) <= 5


def test_plan_topics_are_asked_in_order() -> None:
    """decide() walks the PlanItems in order, one main question each."""
    final, _ = _run(_inputs(), [CLEAN_ANSWER] * 5)

    asked = [t.topic for t in final["history"] if not t.is_follow_up]
    assert asked == final["plan"]


def test_without_a_resume_the_analyze_node_never_runs() -> None:
    """No resume text and no analysis: straight to plan, analyzer untouched."""
    inputs = _inputs()
    inputs.pop("resume_summary")
    llm = FakeLLMClient()
    graph = build_graph(
        llm=llm, evaluator=MockEvaluator(), analyzer=_must_not_analyze
    )

    final = run_scripted(graph, inputs, [CLEAN_ANSWER] * 5)

    assert final.get("resume_analysis") is None
    assert final["interview_plan"] is not None
    assert all(
        item.kind != "resume_project" for item in final["interview_plan"].items
    )


def test_a_pre_parsed_analysis_skips_the_analyzer() -> None:
    """--resume-json supplies the analysis, so no analyzer call is needed."""
    analysis = ResumeAnalysis.model_validate_json(SAMPLE.read_text(encoding="utf-8"))
    llm = FakeLLMClient()
    graph = build_graph(
        llm=llm, evaluator=MockEvaluator(), analyzer=_must_not_analyze
    )

    final = run_scripted(
        graph,
        _inputs(resume_analysis=analysis, resume_summary=None),
        [CLEAN_ANSWER] * 5,
    )

    assert final["resume_analysis"] == analysis
    assert any(
        item.kind == "resume_project" for item in final["interview_plan"].items
    )
