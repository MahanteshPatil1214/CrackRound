"""Ask node (Day 3): warm-up mode, resume skill scope, resume-project questions."""
from __future__ import annotations

import pytest

from agent.config_loader import load_interview, load_levels
from agent.mock_resume_analyzer import MOCK_ANALYSIS
from agent.nodes.ask import make_ask_node
from agent.planning import InterviewPlan, PlanItem, build_default_plan
from agent.state import InterviewState
from fakes import FakeLLMClient
from llm.client import LLMResult, LLMUsage

LEVELS = load_levels()
INTERVIEW = load_interview()
CORE_TOPICS = list(LEVELS.topics["backend"])

RESUME_PLAN = build_default_plan(
    role="backend",
    level="fresher",
    difficulty="medium",
    core_topics=CORE_TOPICS,
    resume=MOCK_ANALYSIS,
    total_questions=INTERVIEW.max_main_questions,
    followup_cap=INTERVIEW.follow_up.max_per_topic,
)
PROJECT_TOPIC = next(
    item.topic for item in RESUME_PLAN.items if item.kind == "resume_project"
)


class ProjectJsonLLM(FakeLLMClient):
    """FakeLLM that answers resume_project calls with fixed JSON."""

    def __init__(self, planner_text: str) -> None:
        super().__init__()
        self.project_text = planner_text

    def complete(self, prompt: str, variables: dict[str, str] | None = None) -> LLMResult:
        if (variables or {}).get("mode") == "resume_project":
            self.calls.append({"prompt": prompt, "variables": variables or {}})
            return LLMResult(
                text=self.project_text,
                usage=LLMUsage(model="scripted", prompt_tokens=0, completion_tokens=0),
            )
        return super().complete(prompt, variables)


def _state(topic: str, **overrides) -> InterviewState:
    base = dict(
        role="backend",
        level="fresher",
        difficulty="medium",
        resume_analysis=MOCK_ANALYSIS,
        interview_plan=RESUME_PLAN,
        plan=RESUME_PLAN.topics(),
        current_topic=topic,
        turn_count=0,
        decision="start",
    )
    base.update(overrides)
    return InterviewState(**base)


def _ask(state: InterviewState, llm: FakeLLMClient) -> dict:
    return make_ask_node(llm, LEVELS, INTERVIEW)(state)


def test_resume_project_question_names_the_project() -> None:
    """The project turn asks about the real project, with 3-5 grading points."""
    llm = FakeLLMClient()

    result = _ask(_state(PROJECT_TOPIC), llm)

    assert PROJECT_TOPIC in result["current_question"]
    assert result["current_question_id"] == "resume_project"
    assert 3 <= len(result["current_expected_points"]) <= 5
    assert result["is_follow_up"] is False


def test_resume_project_json_reply_is_used_when_the_model_returns_it() -> None:
    """A well-formed {"question", "expected_points"} reply wins over the template."""
    llm = ProjectJsonLLM(
        '{"question": "In Expense Tracker API how did you design the monthly '
        'report query?", "expected_points": ["names the aggregation used", '
        '"explains the date filter"]}'
    )

    result = _ask(_state(PROJECT_TOPIC), llm)

    assert "monthly report query" in result["current_question"]
    # two points from the model are topped up from the resume facts to three
    assert len(result["current_expected_points"]) == 3


def test_resume_project_question_never_leaves_the_resume_facts() -> None:
    """The project prompt carries the name, description and stack it may use."""
    llm = FakeLLMClient()

    _ask(_state(PROJECT_TOPIC), llm)

    call = next(c for c in llm.calls if c["variables"].get("mode") == "resume_project")
    project = next(p for p in MOCK_ANALYSIS.projects if p.name == PROJECT_TOPIC)
    assert project.name in call["prompt"]
    assert project.description in call["prompt"]
    for technology in project.tech_stack:
        assert technology in call["prompt"]


def test_a_project_ref_missing_from_the_resume_fails_loudly() -> None:
    """A plan item pointing at a project we never parsed must not ask about it."""
    ghost_plan = InterviewPlan(
        items=[
            PlanItem(
                topic="Ghost Project",
                kind="resume_project",
                source="resume",
                target_difficulty="medium",
                max_followups=1,
                project_ref="Ghost Project",
            )
        ],
        total_questions=1,
        rationale="r",
    )
    state = _state("Ghost Project", interview_plan=ghost_plan, plan=["Ghost Project"])

    with pytest.raises(RuntimeError, match="not in the resume analysis"):
        _ask(state, FakeLLMClient())


def test_warmup_item_is_asked_in_warmup_mode_at_easy_depth() -> None:
    """The first plan item opens the interview: greeting mode, easy bank slot."""
    warmup_topic = RESUME_PLAN.items[0].topic
    llm = FakeLLMClient()

    # junior has an easy programming_fundamentals slot in the bank to prove
    # the plan item's difficulty (not the session's) drives the lookup
    result = _ask(_state(warmup_topic, level="junior"), llm)

    call = llm.calls[0]
    assert call["variables"]["mode"] == "warmup"
    assert call["variables"]["difficulty"] == "easy"
    assert result["current_question_id"].startswith("be_junior_easy_")


def test_skill_topic_gets_its_scope_from_the_resume() -> None:
    """A skill the bank has never heard of is scoped by the resume skill prompt."""
    skill_item = next(i for i in RESUME_PLAN.items if i.kind == "skill_topic")
    llm = FakeLLMClient()

    result = _ask(_state(skill_item.topic), llm)

    scope = llm.calls[0]["variables"]["topic_scope"]
    assert skill_item.topic in scope
    assert "resume skill" in scope
    assert result["current_question"].strip()


def test_state_without_a_plan_keeps_the_day_2_behaviour() -> None:
    """No interview_plan (old state shape) -> plain opening at session difficulty."""
    state = InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=CORE_TOPICS,
        current_topic="programming_fundamentals",
    )
    llm = FakeLLMClient()

    result = _ask(state, llm)

    assert llm.calls[0]["variables"]["mode"] == "opening"
    assert llm.calls[0]["variables"]["difficulty"] == "medium"
    assert result["current_question_id"].startswith("be_junior_medium_")


def test_warmup_llm_failure_still_greets_and_asks_the_template_question() -> None:
    """Warm-up with a dead LLM: intro line + deterministic easy question."""

    class RaisingLLM(FakeLLMClient):
        def complete(self, prompt, variables=None):
            raise ConnectionError("boom")

    # data_structures has no easy bank slot for backend/junior, so the
    # offline template must supply the question after the intro line
    plan = InterviewPlan(
        items=[
            PlanItem(
                topic="data_structures",
                kind="warmup",
                source="default",
                target_difficulty="easy",
                max_followups=1,
            )
        ],
        total_questions=1,
        rationale="r",
    )
    state = _state(
        "data_structures",
        level="junior",
        interview_plan=plan,
        plan=["data_structures"],
    )

    result = _ask(state, RaisingLLM())

    question = result["current_question"]
    assert question.startswith("This is a junior backend interview")
    assert "data_structures" in question
