"""Cross-session memory tests (Day 4, step 12).

Session 1 saves its answers through MemoryInterface; session 2 for the same
user must build a plan that revisits at least one weak topic from session 1.
Everything runs on FakeLLMClient + MockEvaluator, so no API key and no
database file are needed.
"""
from __future__ import annotations

from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from agent.mock_memory import MockMemory
from agent.mock_resume_analyzer import MOCK_ANALYSIS
from agent.session_memory import save_session_answers
from fakes import FakeLLMClient
from langgraph.types import Command

CLEAN_ANSWER = " ".join(["example"] * 15) + " x"  # mock average 3.0 -> not weak
# Day 6: 5 words clears the input guard's min_words; 18 chars keeps the
# mock average at 1.75, so this topic still counts as weak.
SHORT_ANSWER = "hmm this is tricky"  # mock average 1.75 -> weak
USER_ID = "u_memory_session"
WEAK_TOPIC = "databases_sql"


def _run_session(
    session_id: str,
    answers_by_topic: dict[str, str],
    *,
    memory: MockMemory,
    resume=None,
) -> dict:
    """Run one full session; each answer is chosen by the topic being asked."""
    llm = FakeLLMClient()
    graph = build_graph(llm=llm, evaluator=MockEvaluator(), memory=memory)
    inputs = {
        "role": "backend",
        "level": "junior",
        "difficulty": "medium",
        "user_id": USER_ID,
        "session_id": session_id,
    }
    if resume is not None:
        inputs["resume_analysis"] = resume
    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke(inputs, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        answer = answers_by_topic.get(payload["topic"], CLEAN_ANSWER)
        result = graph.invoke(Command(resume=answer), config)
    return graph.get_state(config).values


def test_session_one_saves_its_weak_topics() -> None:
    """Session 1 persists evaluated turns and flags the topic scored low."""
    memory = MockMemory()
    memory.clear()  # the mock store is class-level: isolate this test

    final = _run_session(
        "sess_mem_save", {WEAK_TOPIC: SHORT_ANSWER}, memory=memory
    )
    saved = save_session_answers(memory, final)

    assert saved > 0
    records = memory.get_history(USER_ID, "sess_mem_save")
    assert len(records) == saved
    assert all(record["topic"] for record in records)
    # bank questions carry their question id; generated follow-ups have none
    assert any(record["question_id"] for record in records)
    assert memory.get_weak_topics(USER_ID) == [WEAK_TOPIC]


def test_second_session_plan_includes_a_weak_topic() -> None:
    """Session 2 for the same user starts from session 1's weak topics."""
    memory = MockMemory()
    memory.clear()

    first = _run_session(
        "sess_mem_first", {WEAK_TOPIC: SHORT_ANSWER}, memory=memory
    )
    save_session_answers(memory, first)
    weak = memory.get_weak_topics(USER_ID)
    assert weak == [WEAK_TOPIC]  # session 1 left a weak topic behind

    second = _run_session(
        "sess_mem_second", {}, memory=memory, resume=MOCK_ANALYSIS
    )

    plan = second["interview_plan"]
    assert set(weak) & set(plan.topics()), "session 2 must plan a weak topic"
    carried = second["carried_weak_topics"]
    assert carried, "the planner must record which weak topics it carried"
    assert set(carried) <= set(plan.topics())
    # one difficulty step easier than the last attempt (medium -> easy)
    assert plan.item_for(carried[0]).target_difficulty == "easy"
    assert WEAK_TOPIC in plan.rationale  # and say so in the rationale
