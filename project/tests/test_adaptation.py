"""Adaptation and hint tests (Day 4, step 9): difficulty moves, hints are bounded.

All graph runs use FakeLLMClient + MockEvaluator, so they are deterministic
and need no API key.
"""
from __future__ import annotations

from agent.config_loader import load_interview
from agent.contracts import EvaluatorOutput
from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from agent.nodes.adapt import make_adapt_node
from agent.state import InterviewState, Turn
from fakes import FakeLLMClient, run_scripted

LONG_ANSWER = " ".join(["answer"] * 50)      # mock average ~4.0 -> strong
# Day 6: must clear the input guard's min_words to be scorable; 18 chars
# keeps the mock jitter at the same average 1.75 as the old 2-word answer.
SHORT_ANSWER = "hmm this is tricky"           # mock average 1.75 -> weak
CLEAN_ANSWER = " ".join(["example"] * 15) + " x"  # mock average 3.0 -> safe
UNKNOWN_ANSWER = "I don't know"               # unknown pattern -> hint


def _inputs(session_id: str) -> dict:
    return {
        "role": "backend",
        "level": "junior",
        "difficulty": "medium",
        "user_id": "test_user",
        "session_id": session_id,
    }


def _run(session_id: str, answers: list[str]) -> tuple[dict, FakeLLMClient]:
    """Run the graph with scripted answers; return (final state, llm fake)."""
    llm = FakeLLMClient()
    graph = build_graph(llm=llm, evaluator=MockEvaluator())
    return run_scripted(graph, _inputs(session_id), answers), llm


def _hint_calls(llm: FakeLLMClient) -> list[dict]:
    """Every hint request the hint node made through the LLM client."""
    return [c for c in llm.calls if c["variables"].get("mode") == "hint"]


def test_strong_scripted_answers_raise_the_difficulty() -> None:
    """Consistently strong answers step medium -> hard and later questions follow."""
    final, llm = _run("adapt_strong", [LONG_ANSWER] * 12)

    changes = final["difficulty_history"]
    assert changes, "strong answers must move the difficulty"
    assert (changes[0].old, changes[0].new) == ("medium", "hard")
    assert final["current_difficulty"] == "hard"
    asked = [
        c["variables"]["difficulty"]
        for c in llm.calls
        if c["variables"].get("mode") in ("warmup", "opening", "generate")
    ]
    assert asked[0] == "easy"       # the plan still sets the start value
    assert asked[-1] == "hard"      # later questions are asked harder


def test_weak_scripted_answers_lower_the_difficulty_and_hint() -> None:
    """Weak answers step medium -> easy and the candidate gets a hint."""
    final, llm = _run("adapt_weak", [SHORT_ANSWER] * 14)

    changes = final["difficulty_history"]
    assert [(c.old, c.new) for c in changes] == [("medium", "easy")]
    assert final["current_difficulty"] == "easy"
    assert _hint_calls(llm), "stepping down must offer the candidate a hint"
    assert final["hints_total"] >= 1


def test_no_change_in_the_middle_of_a_follow_up_chain() -> None:
    """Even a terrible follow-up answer defers the change to the next main question."""
    interview = load_interview()
    weak = EvaluatorOutput(
        scores={"correctness": 1, "depth": 1, "examples": 1, "clarity": 1},
        feedback="weak",
        confidence=0.5,
        model_answer="-",
    )
    state = InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        current_topic="databases_sql",
        turn_count=2,
        history=[
            Turn(question="Q1", answer="thin", topic="databases_sql", evaluation=weak),
            Turn(
                question="Q1 follow-up",
                answer="thinner",
                topic="databases_sql",
                evaluation=weak,
                is_follow_up=True,
            ),
        ],
    )

    updates = make_adapt_node(interview)(state)

    # average 1.0 would clearly step down, but we are inside a follow-up chain
    assert "current_difficulty" not in updates
    assert "difficulty_history" not in updates
    assert "deferred" in updates["adapt_decision"]


def test_at_most_one_hint_per_question() -> None:
    """No question is ever hinted twice, however many answers fail."""
    final, llm = _run("hint_once", [UNKNOWN_ANSWER] * 12)

    hints_per_question: dict[str, int] = {}
    for call in _hint_calls(llm):
        question = call["variables"]["question"]
        hints_per_question[question] = hints_per_question.get(question, 0) + 1
    assert hints_per_question, "a struggling candidate must get a hint"
    assert all(count == 1 for count in hints_per_question.values())
    assert final["hints_total"] == len(_hint_calls(llm))


def test_i_dont_know_triggers_a_hint_then_moves_on() -> None:
    """"I don't know" -> one hint, one retry of the SAME question, then on we go."""
    final, llm = _run("idk_hint", [UNKNOWN_ANSWER] + [CLEAN_ANSWER] * 8)

    assert len(_hint_calls(llm)) == 1  # hint once, never twice
    first, retry = final["history"][0], final["history"][1]
    assert first.answer == UNKNOWN_ANSWER
    assert retry.question == first.question  # same question, not a new one
    assert retry.is_follow_up is False
    # the interview moved on: later questions cover other topics and finish
    assert len({turn.topic for turn in final["history"]}) > 1
    assert final["completed"] is True
