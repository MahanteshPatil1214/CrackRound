"""Input guard tests (Day 6, steps 5-6): classification and behaviour.

Rules decide every class straight from config/input_guard.yaml; the small
LLM check only runs when the rules are inconclusive, and it can never
reject a real answer (garbage verdicts and provider failures assume
valid). Behaviour: one redirect per question, the SAME question asked
again, the retry scored, no invented scores, no repeated redirects, and
the runner shows the redirect line under the right question number.
"""
from __future__ import annotations

import pytest
from langgraph.types import Command

import run_terminal as rt
from agent.config_loader import load_interview
from agent.graph import build_graph
from agent.input_guard import (
    COPY_PASTE,
    ECHOES_QUESTION,
    EMPTY,
    GIBBERISH,
    NEEDS_CHECK,
    OFF_TOPIC,
    TOO_SHORT,
    VALID,
    VERY_LONG,
    HANDLED_CLASSES,
    GuardConfig,
    classify_answer,
    llm_check,
    load_guard,
)
from agent.mock_evaluator import MockEvaluator
from agent.state import InterviewState
from agent.nodes.guard import route_after_guard
from fakes import FakeLLMClient
from tools.quality_checks import lint_message

INTERVIEW = load_interview()
GUARD = load_guard()

CLEAN_ANSWER = " ".join(["example"] * 15) + " x"
GARBAGE = "xqjzv wpqrts zxcvb nmqwr plmtk"
TOO_SHORT_ANSWER = "ok"
WEIRD = "The quarterly revenue targets for the sales team improved last quarter."
LONG_ANSWER = " ".join(["answer"] * 401)
QUESTION = "How does a database index speed up a query on large tables?"
POINTS = ["B-tree keeps keys sorted", "index scans avoid full table scans"]


def classify(answer: str, question: str = QUESTION, points: list[str] | None = None):
    """Classify with the real config; no LLM involved in the rules."""
    return classify_answer(
        answer,
        question=question,
        expected_points=POINTS if points is None else points,
        interview=INTERVIEW,
        guard=GUARD,
    ).input_class


# --- step 5: the rules ------------------------------------------------------

def test_empty_answer_is_empty() -> None:
    assert classify("") == EMPTY


def test_one_word_answer_is_too_short() -> None:
    assert classify("ok") == TOO_SHORT


def test_known_unknown_reply_is_valid_for_the_hint_flow() -> None:
    """'I don't know' is not garbage - the hint flow owns it."""
    assert classify("I don't know") == VALID


def test_keyboard_mash_is_gibberish() -> None:
    assert classify(GARBAGE) == GIBBERISH


def test_answer_over_the_word_cap_is_very_long() -> None:
    assert classify(LONG_ANSWER) == VERY_LONG


def test_answer_that_repeats_the_question_is_echoes() -> None:
    assert classify(f"Q: {QUESTION} A: {QUESTION}") == ECHOES_QUESTION


def test_answer_pasting_the_grading_points_is_copy_paste() -> None:
    assert classify(" and ".join(POINTS)) == COPY_PASTE


def test_answer_sharing_a_content_word_is_valid_without_an_llm_call() -> None:
    answer = "The database index keeps keys sorted so lookups skip full scans."
    assert classify(answer) == VALID


def test_answer_with_no_overlap_needs_the_llm_check() -> None:
    assert classify(WEIRD) == NEEDS_CHECK


# --- step 5: the small LLM check --------------------------------------------

class ScriptedLLM:
    """Returns scripted verdicts for the input-guard check; then canned."""

    def __init__(self, texts: list) -> None:
        self.texts = list(texts)
        self.calls: list[dict] = []

    def complete(self, prompt: str, variables: dict | None = None):
        from llm.client import LLMResult, LLMUsage

        variables = variables or {}
        self.calls.append({"prompt": prompt, "variables": variables})
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        if isinstance(text, Exception):
            raise text
        return LLMResult(
            text=text, usage=LLMUsage(model="s", prompt_tokens=0, completion_tokens=0)
        )


def check(llm) -> str:
    return llm_check(llm, question=QUESTION, answer=WEIRD,
                     topic="databases_sql", guard=GUARD)


def test_llm_check_accepts_off_topic() -> None:
    assert check(ScriptedLLM(["off_topic"])) == OFF_TOPIC


def test_llm_check_accepts_valid() -> None:
    assert check(ScriptedLLM(["valid"])) == VALID


def test_llm_check_assumes_valid_on_a_garbage_reply() -> None:
    assert check(ScriptedLLM(["not sure"])) == VALID


def test_llm_check_never_raises_when_the_provider_is_down() -> None:
    class Down:
        def complete(self, prompt, variables=None):
            raise ConnectionError("provider down")

    assert check(Down()) == VALID


# --- step 5/6: config -------------------------------------------------------

def test_guard_config_requires_a_line_for_every_handled_class() -> None:
    data = dict(GUARD.model_dump())
    data["redirects"] = {k: v for k, v in data["redirects"].items() if k != "empty"}
    with pytest.raises(ValueError, match="empty"):
        GuardConfig(**data)


def test_guard_config_rejects_a_word_cap_below_the_short_cap() -> None:
    data = dict(GUARD.model_dump())
    data["min_words"] = data["max_words"]
    with pytest.raises(ValueError, match="max_words"):
        GuardConfig(**data)


def test_every_handled_class_has_a_redirect_line() -> None:
    assert set(GUARD.redirects) == set(HANDLED_CLASSES)
    assert GUARD.max_redirects >= 1


@pytest.mark.parametrize("cls", sorted(HANDLED_CLASSES))
def test_redirect_lines_pass_the_day6_linter(cls: str) -> None:
    """The candidate sees these lines - they must obey the quality rules."""
    assert lint_message(GUARD.redirects[cls]) == []


# --- step 6: the router -----------------------------------------------------

def _state(**kwargs) -> InterviewState:
    return InterviewState(role="backend", level="junior", difficulty="medium", **kwargs)


def test_router_scores_a_valid_answer() -> None:
    assert route_after_guard(_state(input_class=VALID)) == "evaluate"


def test_router_asks_again_when_a_redirect_was_just_set() -> None:
    state = _state(input_class=GIBBERISH, pending_redirect="retype", redirects_used=1)
    assert route_after_guard(state) == "wait_for_answer"


def test_router_skips_scoring_when_the_redirect_budget_is_spent() -> None:
    state = _state(input_class=GIBBERISH, redirects_used=GUARD.max_redirects)
    assert route_after_guard(state) == "adapt"


def test_router_prefers_a_typed_end_over_a_stale_verdict() -> None:
    state = _state(input_class=GIBBERISH, end_requested=True)
    assert route_after_guard(state) == "evaluate"


# --- step 6: graph behaviour ------------------------------------------------

def run_guarded(llm, answers: list[str], session_id: str):
    """Drive the graph, collecting every interrupt payload shown to the runner."""
    graph = build_graph(llm=llm, evaluator=MockEvaluator())
    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke(
        {"role": "backend", "level": "junior", "difficulty": "medium",
         "user_id": "test_user", "session_id": session_id},
        config,
    )
    payloads = []
    for answer in answers:
        if "__interrupt__" not in result:
            break
        payloads.append(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=answer), config)
    if "__interrupt__" in result:
        payloads.append(result["__interrupt__"][0].value)
    return graph.get_state(config).values, payloads


def test_unusable_answer_gets_one_redirect_and_the_retry_is_scored() -> None:
    final, payloads = run_guarded(
        FakeLLMClient(),
        [GARBAGE, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER],
        "guard_redirect",
    )

    first, retry = final["history"][0], final["history"][1]
    assert first.input_class == GIBBERISH
    assert first.evaluation is None          # never a fake score
    assert retry.question == first.question  # the SAME question again
    assert retry.evaluation is not None      # the retry is what gets scored
    redirects = [p for p in payloads if p.get("redirect")]
    assert len(redirects) == 1               # exactly one, never repeated
    assert redirects[0]["redirect"] == GUARD.redirects[GIBBERISH]
    assert final["completed"] is True


def test_second_unusable_answer_never_repeats_the_redirect() -> None:
    final, payloads = run_guarded(
        FakeLLMClient(),
        [GARBAGE, TOO_SHORT_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER],
        "guard_twice",
    )

    assert sum(1 for p in payloads if p.get("redirect")) == 1
    first, second, third = final["history"][:3]
    assert first.input_class == GIBBERISH and first.evaluation is None
    assert second.input_class == TOO_SHORT and second.evaluation is None
    assert third.evaluation is not None      # the interview moved on
    assert final["completed"] is True


def test_very_long_answer_is_truncated_and_scored_without_a_redirect() -> None:
    final, payloads = run_guarded(
        FakeLLMClient(),
        # extra answers: a follow-up can spend one before the last question
        [LONG_ANSWER] + [CLEAN_ANSWER] * 7,
        "guard_long",
    )

    assert final["history"][0].input_class == VERY_LONG
    assert final["history"][0].evaluation is not None
    assert not any(p.get("redirect") for p in payloads)
    assert final["completed"] is True


def test_off_topic_verdict_from_the_llm_check_redirects() -> None:
    class GuardLLM(FakeLLMClient):
        """First input-guard check: off_topic; later checks behave normally."""

        def __init__(self) -> None:
            super().__init__()
            self.seen = False

        def complete(self, prompt, variables=None):
            variables = variables or {}
            if variables.get("mode") == "input_guard" and not self.seen:
                from llm.client import LLMResult, LLMUsage

                self.seen = True
                self.calls.append({"prompt": prompt, "variables": variables})
                return LLMResult(
                    text="off_topic",
                    usage=LLMUsage(model="fake", prompt_tokens=0, completion_tokens=0),
                )
            return super().complete(prompt, variables)

    final, payloads = run_guarded(
        GuardLLM(),
        [WEIRD, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER],
        "guard_offtopic",
    )

    assert final["history"][0].input_class == OFF_TOPIC
    assert final["history"][0].evaluation is None
    assert final["history"][1].evaluation is not None
    assert sum(1 for p in payloads if p.get("redirect")) == 1


def test_the_redirect_budget_resets_for_every_new_question() -> None:
    final, payloads = run_guarded(
        FakeLLMClient(),
        [GARBAGE, CLEAN_ANSWER, GARBAGE, CLEAN_ANSWER, CLEAN_ANSWER],
        "guard_budget",
    )

    redirects = [p for p in payloads if p.get("redirect")]
    assert len(redirects) == 2               # one per question, never two for one
    unusable = [t for t in final["history"] if t.evaluation is None]
    assert [t.input_class for t in unusable] == [GIBBERISH, GIBBERISH]
    assert final["completed"] is True


def test_typed_end_while_redirected_finishes_cleanly() -> None:
    graph = build_graph(llm=FakeLLMClient(), evaluator=MockEvaluator())
    config = {"configurable": {"thread_id": "guard_end"}}
    inputs = {"role": "backend", "level": "junior", "difficulty": "medium",
              "user_id": "test_user", "session_id": "guard_end"}

    graph.invoke(inputs, config)
    result = graph.invoke(Command(resume=GARBAGE), config)
    assert result["__interrupt__"][0].value.get("redirect")
    graph.invoke(Command(resume="end"), config)
    final = graph.get_state(config).values

    assert final["completed"] is True
    # The answer given before 'end' stays in the transcript, unscored.
    assert final["history"] and final["history"][-1].evaluation is None
    assert final["history"][-1].input_class == GIBBERISH


# --- step 6: the runner shows the redirect ----------------------------------

class StubGraph:
    """Feeds scripted interrupt payloads to run_interview, then finishes."""

    def __init__(self, payloads: list[dict], final: dict) -> None:
        self.payloads = list(payloads)
        self.final = final

    @staticmethod
    def _interrupt(payload: dict) -> dict:
        # run_interview reads result["__interrupt__"][0].value like LangGraph.
        from types import SimpleNamespace

        return {"__interrupt__": [SimpleNamespace(value=payload)]}

    def invoke(self, thing, config=None):
        if not self.payloads:
            return {}                              # interview over
        return self._interrupt(self.payloads.pop(0))

    def get_state(self, config):
        from types import SimpleNamespace

        return SimpleNamespace(values=self.final)


def _run_runner(monkeypatch, payloads, final, answers):
    """Run run_interview against a stub graph; return (stdout, messages)."""
    from agent.mock_memory import MockMemory

    captured: list[list[dict]] = []
    monkeypatch.setattr(rt, "build_graph", lambda **kwargs: StubGraph(payloads, final))
    monkeypatch.setattr(rt, "build_memory", MockMemory)
    monkeypatch.setattr(rt, "save_transcript", lambda state, msgs: captured.append(msgs) or None)
    monkeypatch.setattr(rt, "_stdin_has_pending", lambda: False)
    # read_answer() consumes lines until an empty one: [answer, ""] per reply
    # (an empty answer IS the empty line, so it is a single element)
    queue: list[str] = []
    for answer in answers:
        if answer == "":
            queue.append("")
        else:
            queue.extend([answer, ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": queue.pop(0))
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rt.run_interview({"role": "backend", "level": "junior",
                          "difficulty": "medium", "user_id": "u",
                          "session_id": "sess_runner"})
    return buf.getvalue(), captured[0]


def test_runner_shows_the_redirect_under_the_right_question(monkeypatch) -> None:
    question = {"question": "Q1: what is a database index?",
                "topic": "databases_sql", "hint": "", "redirect": ""}
    redirect = dict(question, redirect=GUARD.redirects[EMPTY])
    final = {"completed": True, "history": [], "user_id": "u",
             "session_id": "sess_runner"}

    out, messages = _run_runner(
        monkeypatch, [question, redirect], final,
        answers=["", "a proper answer", ""],   # empty submit, then the retry
    )

    assert out.count("--- Question 1 ---") == 1   # the redirect does not advance
    assert "Note (question 1):" in out
    assert GUARD.redirects[EMPTY] in out
    assert "Try that question again:" in out
    assert [m["kind"] for m in messages] == ["question", "redirect"]
    assert all(m["question"] == 1 for m in messages)


def test_runner_keeps_a_hint_on_its_own_question_number(monkeypatch) -> None:
    question = {"question": "Q1: what is a database index?",
                "topic": "databases_sql", "hint": "", "redirect": ""}
    hint = dict(question, hint="Think about sorted lookups.")
    final = {"completed": True, "history": [], "user_id": "u",
             "session_id": "sess_runner"}

    out, messages = _run_runner(
        monkeypatch, [question, hint], final,
        answers=["first try", "second try", ""],
    )

    assert "Hint (question 1):" in out          # the hint belongs to question 1
    assert out.count("--- Question 1 ---") == 1
    assert [m["kind"] for m in messages] == ["question", "hint"]
