"""Planner node (Day 3): LLM plan -> code validation -> one repair -> fallback.

The model is never trusted: a reply that does not parse, or that breaks any
plan rule, costs exactly one repair attempt and then the deterministic
default plan takes over.
"""
from __future__ import annotations

from agent.config_loader import load_interview, load_levels
from agent.mock_resume_analyzer import MOCK_ANALYSIS
from agent.nodes.plan import make_plan_node
from agent.planning import InterviewPlan, PlanItem, build_default_plan
from agent.state import InterviewState
from fakes import FakeLLMClient
from llm.client import LLMResult, LLMUsage

LEVELS = load_levels()
INTERVIEW = load_interview()
CORE_TOPICS = list(LEVELS.topics["backend"])


class PlannerReplyLLM(FakeLLMClient):
    """FakeLLM whose planner reply is a fixed string (other modes unchanged)."""

    def __init__(self, planner_text: str) -> None:
        super().__init__()
        self.planner_text = planner_text

    def complete(self, prompt: str, variables: dict[str, str] | None = None) -> LLMResult:
        if (variables or {}).get("mode") == "plan":
            self.calls.append({"prompt": prompt, "variables": variables or {}})
            return LLMResult(
                text=self.planner_text,
                usage=LLMUsage(model="scripted", prompt_tokens=0, completion_tokens=0),
            )
        return super().complete(prompt, variables)


def _llm_plan() -> InterviewPlan:
    """A valid plan the fake model can return: warm-up on a different topic."""
    topics = ["data_structures", "programming_fundamentals", "databases_sql",
              "rest_apis", "system_design_basics"]
    return InterviewPlan(
        items=[
            PlanItem(
                topic=topics[0],
                kind="warmup",
                source="default",
                target_difficulty="easy",
                max_followups=1,
            ),
            *[
                PlanItem(
                    topic=topic,
                    kind="core_topic",
                    source="default",
                    target_difficulty="medium",
                    max_followups=1,
                )
                for topic in topics[1:]
            ],
        ],
        total_questions=5,
        rationale="the model's own rationale",
    )


def _state(**overrides) -> InterviewState:
    base = dict(role="backend", level="junior", difficulty="medium")
    base.update(overrides)
    return InterviewState(**base)


def _default_plan(state: InterviewState) -> InterviewPlan:
    return build_default_plan(
        role=state.role,
        level=state.level,
        difficulty=state.difficulty,
        core_topics=CORE_TOPICS,
        resume=state.resume_analysis,
        total_questions=INTERVIEW.max_main_questions,
        followup_cap=INTERVIEW.follow_up.max_per_topic,
    )


def test_a_valid_llm_plan_is_the_one_that_runs() -> None:
    """The node stores the model's plan, not its own fallback."""
    state = _state()
    llm = PlannerReplyLLM(_llm_plan().model_dump_json())

    result = make_plan_node(llm, LEVELS, INTERVIEW)(state)

    plan = result["interview_plan"]
    assert plan.rationale == "the model's own rationale"
    assert plan.topics()[0] == "data_structures"
    assert result["plan"] == plan.topics()
    assert result["current_topic"] == "data_structures"
    assert llm.calls[0]["variables"]["mode"] == "plan"


def test_an_unparseable_reply_gets_one_repair_then_the_default_plan() -> None:
    """Garbage in: exactly two planner calls (reply + repair), default plan out."""
    state = _state()
    llm = PlannerReplyLLM("sorry, I cannot produce a plan today")

    result = make_plan_node(llm, LEVELS, INTERVIEW)(state)

    planner_calls = [c for c in llm.calls if c["variables"].get("mode") == "plan"]
    assert len(planner_calls) == 2  # original attempt + one repair, never more
    assert "Repair" in planner_calls[1]["prompt"]
    assert result["interview_plan"] == _default_plan(state)


def test_a_plan_with_an_invented_project_is_rejected() -> None:
    """A project that is not on the resume fails validation and falls back."""
    state = _state(resume_analysis=MOCK_ANALYSIS)
    bad = _llm_plan()
    bad.items[1] = PlanItem(
        topic="Space Colony Sim",
        kind="resume_project",
        source="resume",
        target_difficulty="medium",
        max_followups=1,
        project_ref="Space Colony Sim",
    )
    llm = PlannerReplyLLM(bad.model_dump_json())

    result = make_plan_node(llm, LEVELS, INTERVIEW)(state)

    project_refs = {
        item.project_ref
        for item in result["interview_plan"].items
        if item.project_ref is not None
    }
    assert project_refs and "Space Colony Sim" not in project_refs
    assert project_refs <= {p.name for p in MOCK_ANALYSIS.projects}


def test_resume_items_without_a_resume_are_rejected() -> None:
    """No resume in state means no resume_project items may be planned."""
    state = _state()
    bad = _llm_plan()
    bad.items[1] = PlanItem(
        topic="Expense Tracker API",
        kind="resume_project",
        source="resume",
        target_difficulty="medium",
        max_followups=1,
        project_ref="Expense Tracker API",
    )
    llm = PlannerReplyLLM(bad.model_dump_json())

    result = make_plan_node(llm, LEVELS, INTERVIEW)(state)

    kinds = [item.kind for item in result["interview_plan"].items]
    assert "resume_project" not in kinds
    assert result["interview_plan"] == _default_plan(state)


def test_the_default_plan_is_also_a_valid_plan() -> None:
    """The fallback itself satisfies every rule (the node raises otherwise)."""
    state = _state(resume_analysis=MOCK_ANALYSIS)

    result = make_plan_node(PlannerReplyLLM("no"), LEVELS, INTERVIEW)(state)

    assert result["interview_plan"] == _default_plan(state)
    assert len(result["plan"]) == INTERVIEW.max_main_questions
