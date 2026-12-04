"""Integration: a full interview with Dev B's REAL evaluator (Task 7).

Marked ``integration`` and skipped unless LLM_API_KEY is configured: the run
makes real Groq calls through the evaluator only (questions come from the
FakeLLMClient), so it verifies the EVALUATOR=real wiring end to end without
paying for an LLM interview. The answer script is realistic so the evaluator
can quote from it, and long enough to finish no matter how it scores.
"""
from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

from agent.config_loader import load_levels  # noqa: F401 - ensures sys.path conftest ran
from agent.graph import build_graph
from agent.nodes.evaluate import load_evaluator
from fakes import FakeLLMClient, run_scripted
from llm.client import PROJECT_ROOT

# Mirror llm/client.py's .env discovery (project first, then repo root).
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT.parent / ".env")

HAS_API_KEY = bool(os.getenv("LLM_API_KEY", "").strip())

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not HAS_API_KEY, reason="LLM_API_KEY not configured"),
]

# Realistic answer script: whatever the real evaluator scores, each topic
# costs at most 2 turns (main + one follow-up) and the 5th main ends the
# interview - so 9 answers always finish. Mix of strong, medium, weak and
# one "I don't know" to exercise every decide branch against the real API.
STRONG_ANSWER = (
    "A primary key uniquely identifies each row and cannot contain nulls, so "
    "the database relies on it to enforce uniqueness. For example I would make "
    "employee_id the primary key of an employees table and reference it with a "
    "foreign key from the department table, and since the key is indexed those "
    "joins stay fast even as the table grows."
)
MEDIUM_ANSWER = (
    "I would create an index on the columns that appear in the where clause, "
    "because then the database can do an index lookup instead of a full table "
    "scan. The trade-off is that every write has to update the index too."
)
WEAK_ANSWER = "It makes the queries faster because the database finds rows quickly."
UNKNOWN_ANSWER = "I don't know"
SCRIPT = [STRONG_ANSWER, MEDIUM_ANSWER, WEAK_ANSWER, STRONG_ANSWER,
          MEDIUM_ANSWER, UNKNOWN_ANSWER, STRONG_ANSWER, MEDIUM_ANSWER,
          WEAK_ANSWER]


def test_full_interview_with_real_evaluator() -> None:
    """The graph completes a 5-question interview scored by RealEvaluator.

    Real evaluators legitimately fail (429s, invalid output after retries);
    the contract under test is that the graph never crashes, records what it
    could score, and finishes the interview.
    """
    llm = FakeLLMClient()
    graph = build_graph(llm=llm, evaluator=load_evaluator("real"))

    final = run_scripted(
        graph,
        {"role": "backend", "level": "junior", "difficulty": "medium",
         "user_id": "test_user", "session_id": "integration_session"},
        SCRIPT,
    )

    # Task 6: evaluator errors must not crash the interview.
    assert final["completed"] is True
    history = final["history"]
    assert 5 <= len(history) <= 9  # 5 mains + at most one follow-up each
    assert sum(1 for t in history if not t.is_follow_up) == 5

    evaluated = [t for t in history if t.evaluation is not None]
    assert evaluated, "the real evaluator should score at least one turn"
    for turn in evaluated:
        assert 1.0 <= turn.evaluation.average() <= 5.0
        assert turn.evaluation.feedback.strip()
        assert all(1 <= s <= 5 for s in turn.evaluation.scores.values())
    # every scored topic shows up in the running averages
    assert set(final["scores"]) == {t.topic for t in evaluated}
