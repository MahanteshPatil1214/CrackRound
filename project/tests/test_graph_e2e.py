"""End-to-end: the graph runs a full interview with the mock evaluator."""
from __future__ import annotations

from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from fakes import FakeLLMClient, run_scripted

LONG_ANSWER = " ".join(["answer"] * 50)      # >= 40 words -> high score
MEDIUM_ANSWER = " ".join(["example"] * 15)   # 10..39 words -> middle score
SHORT_ANSWER = "too short"                    # < 10 words  -> low score


def _inputs() -> dict:
    return {
        "role": "backend",
        "level": "junior",
        "difficulty": "medium",
        "user_id": "test_user",
        "session_id": "test_session",
    }


def test_full_interview_runs_end_to_end() -> None:
    """Five scripted answers produce five evaluated turns and a completed session."""
    llm = FakeLLMClient()
    graph = build_graph(llm=llm, evaluator=MockEvaluator())
    answers = [SHORT_ANSWER, MEDIUM_ANSWER, LONG_ANSWER, LONG_ANSWER, LONG_ANSWER]

    final = run_scripted(graph, _inputs(), answers)

    assert final["completed"] is True
    assert final["turn_count"] == 5
    assert len(final["history"]) == 5
    assert all(turn.evaluation is not None for turn in final["history"])
    assert final["user_id"] == "test_user"
    assert final["session_id"] == "test_session"
    assert len(llm.calls) == 5


def test_low_score_triggers_follow_up_referencing_the_answer() -> None:
    """The second question is a follow-up whose prompt contains answer #1."""
    llm = FakeLLMClient()
    graph = build_graph(llm=llm, evaluator=MockEvaluator())
    answers = [SHORT_ANSWER, MEDIUM_ANSWER, LONG_ANSWER, LONG_ANSWER, LONG_ANSWER]

    final = run_scripted(graph, _inputs(), answers)

    assert final["history"][0].is_follow_up is False
    assert final["history"][1].is_follow_up is True
    follow_up_call = llm.calls[1]
    assert follow_up_call["variables"]["mode"] == "follow-up"
    assert SHORT_ANSWER in follow_up_call["prompt"]


def test_weak_topic_is_recorded_from_low_average() -> None:
    """A topic averaged below the pass score shows up in weak_topics."""
    graph = build_graph(llm=FakeLLMClient(), evaluator=MockEvaluator())
    answers = [SHORT_ANSWER, MEDIUM_ANSWER, LONG_ANSWER, LONG_ANSWER, LONG_ANSWER]

    final = run_scripted(graph, _inputs(), answers)

    # (1.75 + 3.25) / 2 = 2.5 < pass_score 3.0
    assert final["weak_topics"] == ["programming_fundamentals"]
    assert final["scores"]["programming_fundamentals"] == 2.5
