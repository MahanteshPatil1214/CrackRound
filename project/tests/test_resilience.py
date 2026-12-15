"""Resilience (Day 6, step 10): LLM and evaluator failures never crash a session.

The promised chain for a failing question call is: retry once -> question
bank -> offline template; a failing follow-up falls back to an opening; a
failing evaluator leaves the turn unevaluated (decide just advances); and
any unexpected crash stops the runner with ONE friendly config line - never
a stack trace - while memory, transcript and the summary still save.
"""
from __future__ import annotations

from types import SimpleNamespace

from langgraph.types import Command

import run_terminal as rt
from agent.config_loader import load_interview, load_levels
from agent.contracts import EvaluatorInput, EvaluatorOutput
from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from agent.nodes.ask import make_ask_node
from agent.state import InterviewState, Turn
from fakes import FakeLLMClient, run_scripted

INTERVIEW = load_interview()
LEVELS = load_levels()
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


class DownLLM:
    """Every call raises: a total provider outage."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete(self, prompt: str, variables: dict | None = None):
        self.calls.append({"prompt": prompt, "variables": variables or {}})
        raise ConnectionError("provider down (simulated)")


class FlakyLLM(FakeLLMClient):
    """The FIRST opening call fails; everything else works."""

    def __init__(self) -> None:
        super().__init__()
        self.opening_attempts = 0

    def complete(self, prompt: str, variables: dict | None = None):
        variables = variables or {}
        if variables.get("mode") in {"opening", "generate", "warmup"}:
            self.opening_attempts += 1
            if self.opening_attempts == 1:
                raise ConnectionError("rate limited (simulated)")
        return super().complete(prompt, variables)


class FailingEvaluator:
    """Every evaluation raises - the scorer is down."""

    def evaluate(self, evaluator_input: EvaluatorInput) -> EvaluatorOutput:
        raise RuntimeError("evaluator down (simulated)")


# --- the question chain: retry once -> question bank -> template -------------

def test_opening_question_retries_once_after_an_llm_failure() -> None:
    llm = FlakyLLM()
    graph = build_graph(llm=llm, evaluator=MockEvaluator())
    config = {"configurable": {"thread_id": "flaky_opening"}}

    graph.invoke(dict(SESSION_INPUTS), config)
    # plan + first question: the opening failed once, retried once, worked
    assert llm.opening_attempts == 2

    result = graph.invoke(Command(resume=CLEAN_ANSWER), config)
    assert "__interrupt__" in result  # the interview went on normally
    final = graph.get_state(config).values
    assert "fake question" in final["history"][0].question  # the retry's text


def test_opening_falls_back_to_the_question_bank_when_the_llm_stays_down() -> None:
    llm = DownLLM()
    graph = build_graph(llm=llm, evaluator=MockEvaluator())

    final = run_scripted(graph, dict(SESSION_INPUTS), [CLEAN_ANSWER] * 15)

    first = final["history"][0]
    assert first.question  # a real question was asked, no exception escaped
    assert "fake question" not in first.question  # not an LLM reply
    assert first.question_id not in ("", "generated")  # it came from the bank
    assert final["completed"] is True  # and the interview still finished


def test_interview_completes_when_the_evaluator_always_fails() -> None:
    """Evaluator down -> every turn unevaluated (skip scoring), no crash."""
    graph = build_graph(llm=FakeLLMClient(), evaluator=FailingEvaluator())

    final = run_scripted(graph, dict(SESSION_INPUTS), [CLEAN_ANSWER] * 15)

    assert final["completed"] is True
    assert all(turn.evaluation is None for turn in final["history"])
    mains = sum(1 for turn in final["history"] if not turn.is_follow_up)
    assert mains == INTERVIEW.max_main_questions  # decide just kept advancing
    assert "main questions asked" in final["decision_reason"]


def test_followup_generation_failure_falls_back_to_an_opening(
    monkeypatch,
) -> None:
    """A follow-up that cannot be generated becomes a normal opening."""
    import agent.nodes.ask as ask_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("follow-up prompt file missing (simulated)")

    monkeypatch.setattr(ask_mod, "generate_followup", _boom)
    node = make_ask_node(FakeLLMClient(), LEVELS, INTERVIEW)
    last = Turn(
        question="q1",
        answer=CLEAN_ANSWER,
        topic="topic_a",
        evaluation=_evaluation(),
    )
    state = InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=PLAN,
        current_topic="programming_fundamentals",  # a topic the bank covers
        history=[last],
        decision="follow_up",
    )

    updates = node(state)

    assert updates["is_follow_up"] is False  # an opening, not a follow-up
    assert updates["current_question"]  # something real to ask
    assert updates["current_question_id"] != "generated"  # bank question


# --- the runner: friendly line, no stack trace, saves still run --------------

class ExplodingGraph:
    """Raises on invoke (optionally also on get_state)."""

    def __init__(self, at_state: bool = False) -> None:
        self.at_state = at_state

    def invoke(self, thing, config=None):
        raise RuntimeError("simulated crash: provider exploded")

    def get_state(self, config):
        if self.at_state:
            raise RuntimeError("checkpoint gone (simulated)")
        return SimpleNamespace(
            values={
                "history": [],
                "decision_reason": "stale",
                "user_id": "u",
                "session_id": "sess_crash",
            }
        )


def _run_crashed_runner(monkeypatch, at_state: bool = False) -> str:
    """Run run_interview against a graph that explodes; return stdout."""
    import contextlib
    import io

    from agent.mock_memory import MockMemory

    transcripts: list[list[dict]] = []
    monkeypatch.setattr(
        rt, "build_graph", lambda **kwargs: ExplodingGraph(at_state=at_state)
    )
    monkeypatch.setattr(rt, "build_memory", MockMemory)
    monkeypatch.setattr(
        rt, "save_transcript", lambda state, msgs: transcripts.append(msgs) or None
    )
    monkeypatch.setattr(rt, "_stdin_has_pending", lambda: False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rt.run_interview(
            {"role": "backend", "level": "junior", "difficulty": "medium",
             "user_id": "u", "session_id": "sess_crash"}
        )
    assert len(transcripts) == 1  # the transcript save still ran
    return buf.getvalue()


def test_a_crash_prints_one_friendly_line_and_saves_everything(
    monkeypatch, caplog
) -> None:
    out = _run_crashed_runner(monkeypatch)

    closing = INTERVIEW.end.closing_line.replace(
        "{reason}", INTERVIEW.end.crash_reason
    )
    assert out.count(closing) == 1  # exactly ONE friendly line
    assert "Traceback" not in out  # no stack trace on screen
    assert "simulated crash" not in out  # no raw exception text either
    assert "INTERVIEW ENDED EARLY" in out  # the summary still prints
    assert "Interview stopped by an unexpected problem" in caplog.text  # detail logged


def test_a_crash_even_without_a_readable_state_still_closes(
    monkeypatch,
) -> None:
    out = _run_crashed_runner(monkeypatch, at_state=True)

    closing = INTERVIEW.end.closing_line.replace(
        "{reason}", INTERVIEW.end.crash_reason
    )
    assert out.count(closing) == 1
    assert "Traceback" not in out
    assert "INTERVIEW ENDED EARLY" in out


def test_ctrl_c_stops_the_interview_the_same_friendly_way(monkeypatch) -> None:
    """KeyboardInterrupt (Ctrl+C) is handled like any other sudden stop."""

    class Interrupted:
        def invoke(self, thing, config=None):
            raise KeyboardInterrupt

        def get_state(self, config):
            return SimpleNamespace(values={"history": [], "user_id": "u"})

    from agent.mock_memory import MockMemory

    transcripts: list[list[dict]] = []
    monkeypatch.setattr(rt, "build_graph", lambda **kwargs: Interrupted())
    monkeypatch.setattr(rt, "build_memory", MockMemory)
    monkeypatch.setattr(
        rt, "save_transcript", lambda state, msgs: transcripts.append(msgs) or None
    )
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rt.run_interview(
            {"role": "backend", "level": "junior", "difficulty": "medium",
             "user_id": "u", "session_id": "sess_ctrl_c"}
        )
    out = buf.getvalue()

    closing = INTERVIEW.end.closing_line.replace(
        "{reason}", INTERVIEW.end.crash_reason
    )
    assert out.count(closing) == 1
    assert "Traceback" not in out
    assert len(transcripts) == 1
