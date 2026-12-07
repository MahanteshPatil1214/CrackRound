"""Integration: the real planner LLM answers the planner prompt (Day 3).

Marked ``integration`` and skipped unless an API key is configured: two real
chat-completion calls verify that the JSON contract and the plan rules hold
with an actual model, not just with the offline stub.
"""
from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

from agent.config_loader import load_interview, load_levels
from agent.nodes.plan import _parse_plan, _prompt_values, make_plan_node
from agent.planning import build_default_plan, validate_plan
from agent.state import InterviewState
from llm.client import PROJECT_ROOT, get_llm_client, load_prompt, render_prompt

# Mirror llm/client.py's .env discovery (project first, then repo root).
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT.parent / ".env")

HAS_API_KEY = bool(os.getenv("LLM_API_KEY", "").strip())

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not HAS_API_KEY, reason="LLM_API_KEY not configured"),
]


def _state() -> InterviewState:
    return InterviewState(role="backend", level="junior", difficulty="medium")


def _real_client():
    client = get_llm_client()
    if client.provider == "offline":
        pytest.skip("LLM_PROVIDER=offline - no real model configured")
    return client


def test_real_planner_returns_a_rule_abiding_plan() -> None:
    """One real call: parseable JSON that passes every plan rule in code."""
    client = _real_client()
    levels, interview = load_levels(), load_interview()
    state = _state()
    core = list(levels.topics["backend"])
    default = build_default_plan(
        role=state.role,
        level=state.level,
        difficulty=state.difficulty,
        core_topics=core,
        resume=None,
        total_questions=interview.max_main_questions,
        followup_cap=interview.follow_up.max_per_topic,
    )
    values = _prompt_values(state, levels, interview, core, default)

    reply = client.complete(
        render_prompt(load_prompt("planner_v1.md"), values), variables=values
    )

    plan, error = _parse_plan(reply.text)
    assert plan is not None, error
    assert plan.items[0].kind == "warmup"
    assert plan.items[0].target_difficulty == "easy"
    assert len(plan.items) == interview.max_main_questions
    assert plan.rationale.strip()
    assert validate_plan(
        plan,
        resume=None,
        role=state.role,
        difficulty=state.difficulty,
        known_topics=set(core),
        expected_total=interview.max_main_questions,
        followup_cap=interview.follow_up.max_per_topic,
    ) == []
    assert reply.usage.total_tokens > 0  # usage is logged for every real call


def test_plan_node_runs_against_the_real_model() -> None:
    """The node always hands back a usable plan (model reply or fallback)."""
    client = _real_client()

    result = make_plan_node(client, load_levels(), load_interview())(_state())

    plan = result["interview_plan"]
    assert plan.items[0].kind == "warmup"
    assert len(plan.items) == 5
    assert result["current_topic"] == plan.topics()[0]
