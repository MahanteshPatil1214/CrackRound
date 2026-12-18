"""End conditions (Day 6, step 9): question/time limit, user exit, skips.

decide() ends the interview on any configured reason (end.max_minutes,
max_main_questions, end.max_skips, typed 'end' - or the candidate quitting).
Whatever the reason, the runner must print EXACTLY ONE closing line (config
end.closing_line with the reason filled in) and still save memory, the
transcript and the summary - including an interview that ends after a
single answer.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from langgraph.types import Command
from pydantic import ValidationError

import run_terminal as rt
from agent.config_loader import EndConfig, load_interview
from agent.contracts import EvaluatorOutput
from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from agent.nodes import decide as decide_mod
from agent.nodes import plan as plan_mod
from agent.nodes.decide import make_decide_node
from agent.state import InterviewState, Turn
from fakes import FakeLLMClient, run_scripted

INTERVIEW = load_interview()
PLAN = ["topic_a", "topic_b", "topic_c"]
CLEAN_ANSWER = " ".join(["example"] * 15) + " x"
SESSION_INPUTS = {
    "role": "backend",
    "level": "junior",
    "difficulty": "medium",
    "user_id": "test_user",
}


def _evaluation() -> EvaluatorOutput:
    return EvaluatorOutput(
        scores={"correctness": 3, "depth": 3},
        evidence_quotes=["quote"],
        feedback="solid answer",
        confidence=0.5,
        model_answer="model answer",
    )


def _scored_turn(index: int = 0) -> Turn:
    return Turn(
        question=f"q{index}",
        answer=CLEAN_ANSWER,
        topic="topic_a",
        evaluation=_evaluation(),
    )


def _state(**kwargs) -> InterviewState:
    return InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=PLAN,
        current_topic="topic_a",
        **kwargs,
    )


def _decide():
    return make_decide_node(INTERVIEW)


# --- decide: the time limit --------------------------------------------------

def test_time_limit_ends_the_interview() -> None:
    state = _state(
        history=[_scored_turn()],
        started_at=time.time() - (INTERVIEW.end.max_minutes + 1) * 60,
    )

    result = _decide()(state)

    assert result["decision"] == "end"
    assert result["next_action"] == "end"
    assert "time limit" in result["decision_reason"]
    assert str(INTERVIEW.end.max_minutes) in result["decision_reason"]


def test_time_limit_not_reached_keeps_the_interview_going() -> None:
    state = _state(history=[_scored_turn()], started_at=time.time() - 60)

    result = _decide()(state)

    assert result["decision"] != "end"


def test_a_state_without_a_start_stamp_skips_the_time_check() -> None:
    """States built without the plan node carry 0: no clock, no limit."""
    state = _state(history=[_scored_turn()])
    assert state.started_at == 0

    assert _decide()(state)["decision"] != "end"


# --- decide: too many skips --------------------------------------------------

def test_too_many_unusable_answers_end_the_interview() -> None:
    bad = [
        Turn(question=f"q{i}", answer="", topic="topic_a", input_class="empty")
        for i in range(INTERVIEW.end.max_skips)
    ]

    result = _decide()(_state(history=bad))

    assert result["decision"] == "end"
    assert result["next_action"] == "end"
    assert "in a row" in result["decision_reason"]
    assert str(INTERVIEW.end.max_skips) in result["decision_reason"]


def test_one_unusable_answer_does_not_end_the_interview() -> None:
    turns = [
        _scored_turn(),
        Turn(question="q", answer="", topic="topic_a", input_class="empty"),
    ]

    result = _decide()(_state(history=turns))

    assert result["decision"] == "next_topic"  # advances, interview continues
    assert "no score" in result["decision_reason"]


def test_evaluator_failures_are_not_skips() -> None:
    """A missing score with guard verdict 'valid' means the scorer failed -
    that is resilience territory (step 10), never a candidate skip."""
    turns = [
        Turn(question=f"q{i}", answer=CLEAN_ANSWER, topic="topic_a", input_class="valid")
        for i in range(INTERVIEW.end.max_skips)
    ]

    result = _decide()(_state(history=turns))

    assert result["decision"] != "end"
    assert result["decision"] == "next_topic"


# --- config ------------------------------------------------------------------

def test_end_config_rejects_a_multi_line_closing_line() -> None:
    with pytest.raises(ValueError, match="single non-blank line"):
        EndConfig(
            max_minutes=30,
            max_skips=3,
            closing_line="bye\nsee you",
            quit_reason="bye",
            crash_reason="oops",
            menu_abort_line="bye",
        )


def test_end_thresholds_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        EndConfig(
            max_minutes=0,
            max_skips=3,
            closing_line="bye {reason}",
            quit_reason="bye",
            crash_reason="oops",
            menu_abort_line="bye",
        )


# --- graph: the interview really ends on each reason -------------------------

def _graph() -> tuple:
    graph = build_graph(llm=FakeLLMClient(), evaluator=MockEvaluator())
    config = {"configurable": {"thread_id": f"end_{time.time_ns()}"}}
    return graph, config


def test_interview_ends_after_one_answer_when_end_is_typed() -> None:
    """The headline case: answer ONE question, type 'end', clean finish."""
    graph, config = _graph()

    graph.invoke(dict(SESSION_INPUTS), config)
    result = graph.invoke(Command(resume=CLEAN_ANSWER), config)
    assert "__interrupt__" in result  # a second question is waiting
    graph.invoke(Command(resume="end"), config)
    final = graph.get_state(config).values

    assert final["completed"] is True
    assert final["decision_reason"] == "candidate typed 'end'"
    assert len(final["history"]) == 1  # exactly the one answer that was given
    assert final["history"][0].evaluation is not None  # and it was scored


def test_question_limit_ends_the_interview_with_its_reason() -> None:
    graph, config = _graph()

    final = run_scripted(graph, dict(SESSION_INPUTS), [CLEAN_ANSWER] * 15)

    assert final["completed"] is True
    limit = INTERVIEW.max_main_questions
    assert f"{limit} main questions asked (max {limit})" in final["decision_reason"]
    mains = sum(1 for turn in final["history"] if not turn.is_follow_up)
    assert mains == limit


def test_too_many_skips_end_the_interview() -> None:
    """Empty answers: one redirect per question, then decide calls it."""
    graph, config = _graph()

    final = run_scripted(graph, dict(SESSION_INPUTS), [""] * 12)

    assert final["completed"] is True
    assert "in a row" in final["decision_reason"]
    assert str(INTERVIEW.end.max_skips) in final["decision_reason"]


def test_time_limit_ends_a_running_interview(monkeypatch) -> None:
    """The plan stamps the clock; decide sees it jump past end.max_minutes."""
    start = time.time()
    over_limit = start + (INTERVIEW.end.max_minutes + 1) * 60
    monkeypatch.setattr(plan_mod, "time", SimpleNamespace(time=lambda: start))
    monkeypatch.setattr(
        decide_mod, "time", SimpleNamespace(time=lambda: over_limit)
    )
    graph, config = _graph()

    final = run_scripted(graph, dict(SESSION_INPUTS), [CLEAN_ANSWER])

    assert final["completed"] is True
    assert "time limit" in final["decision_reason"]
    assert final["started_at"] == start  # the plan really stamped it


# --- runner: ONE closing line, and the saves always happen -------------------

class _StubGraph:
    """Serves a single question interrupt, then reports the interview over."""

    def __init__(self, payload: dict, final: dict) -> None:
        self.payload: dict | None = payload
        self.final = final

    def invoke(self, thing, config=None):
        if self.payload is None:
            return {}
        payload, self.payload = self.payload, None
        return {"__interrupt__": [SimpleNamespace(value=payload)]}

    def get_state(self, config):
        return SimpleNamespace(values=self.final)


def _run_runner(monkeypatch, final: dict, answers: list[str]):
    """Run run_interview against the stub graph; return (stdout, transcripts)."""
    import contextlib
    import io

    from agent.mock_memory import MockMemory

    transcripts: list[list[dict]] = []
    question = {
        "question": "Q1: what is a database index?",
        "topic": "topic_a",
        "hint": "",
        "redirect": "",
    }
    monkeypatch.setattr(
        rt, "build_graph", lambda **kwargs: _StubGraph(question, final)
    )
    monkeypatch.setattr(rt, "build_memory", MockMemory)
    monkeypatch.setattr(
        rt, "save_transcript", lambda state, msgs: transcripts.append(msgs) or None
    )
    monkeypatch.setattr(rt, "_stdin_has_pending", lambda: False)
    queue: list[str] = []
    for answer in answers:
        queue.extend([""] if answer == "" else [answer, ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": queue.pop(0))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rt.run_interview(
            {"role": "backend", "level": "junior", "difficulty": "medium",
             "user_id": "u", "session_id": "sess_end"}
        )
    return buf.getvalue(), transcripts


def _one_turn_final(completed: bool, reason: str) -> dict:
    return {
        "completed": completed,
        "decision_reason": reason,
        "history": [
            Turn(question="Q1: what is a database index?",
                 answer="a proper answer", topic="topic_a",
                 evaluation=_evaluation())
        ],
        "scores": {"topic_a": 3.0},
        "user_id": "u",
        "session_id": "sess_end",
    }


def test_runner_prints_one_closing_line_then_saves_everything(monkeypatch) -> None:
    """Ending after one answer: one closing line, THEN memory, transcript
    and the summary - in that order."""
    reason = (
        f"{INTERVIEW.max_main_questions} main questions asked "
        f"(max {INTERVIEW.max_main_questions})"
    )
    final = _one_turn_final(completed=True, reason=reason)

    out, transcripts = _run_runner(monkeypatch, final, answers=["a proper answer"])

    closing = INTERVIEW.end.closing_line.replace("{reason}", reason)
    assert out.count(closing) == 1  # exactly ONE closing line
    assert "Ending the interview early." not in out  # the old second line is gone
    assert out.index(closing) < out.index("Saved 1 answers to memory")  # line first
    assert len(transcripts) == 1  # transcript still saved
    assert "INTERVIEW COMPLETE" in out  # summary (the report) still prints
    assert "Q1 [topic_a]" in out  # the one answer is in the summary


def test_runner_quit_still_prints_one_line_and_saves(monkeypatch) -> None:
    """'quit' exits early: one closing line with the quit reason, and the
    memory/transcript/summary saves still run."""
    final = _one_turn_final(completed=False, reason="stale reason from decide")

    out, transcripts = _run_runner(monkeypatch, final, answers=["quit"])

    closing = INTERVIEW.end.closing_line.replace(
        "{reason}", INTERVIEW.end.quit_reason
    )
    assert out.count(closing) == 1
    assert out.index(closing) < out.index("Saved 1 answers to memory")
    assert len(transcripts) == 1
    assert "INTERVIEW ENDED EARLY" in out


# --- Day 6 bug #3: both end rules trip at the same decide -------------------


def test_skip_limit_wins_over_the_question_limit_when_both_trip() -> None:
    """One good answer, then empty answers to the end: the final decide sees
    BOTH main_count >= max and trailing skips >= max_skips. The closing line
    must blame the unusable answers (the skip rule), not the question budget."""
    graph = build_graph(llm=FakeLLMClient(), evaluator=MockEvaluator())

    final = run_scripted(
        graph, dict(SESSION_INPUTS), [CLEAN_ANSWER] + [""] * 5
    )

    reason = str(final["decision_reason"])
    assert "unusable answers in a row" in reason, reason
    assert "main questions asked" not in reason, reason
    assert final["completed"] is True
