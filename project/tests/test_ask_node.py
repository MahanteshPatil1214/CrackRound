"""Ask node: bank selection, generate fallback, follow-up dispatch (Task 3)."""
from __future__ import annotations

from agent.config_loader import load_interview, load_levels
from agent.contracts import EvaluatorOutput
from agent.nodes import ask as ask_module
from agent.nodes.ask import make_ask_node
from agent.state import InterviewState, Turn
from fakes import FakeLLMClient
from tools.question_bank import get_questions

LEVELS = load_levels()
INTERVIEW = load_interview()


def _state(**overrides) -> InterviewState:
    """A fresh opening-turn state on the first backend topic."""
    base = dict(
        role="backend",
        level="junior",
        difficulty="medium",
        plan=["programming_fundamentals"],
        current_topic="programming_fundamentals",
        turn_count=0,
        decision="start",
    )
    base.update(overrides)
    return InterviewState(**base)


def _ask(state: InterviewState, llm: FakeLLMClient) -> dict:
    """Run the ask node once with a fresh FakeLLM."""
    node = make_ask_node(llm, LEVELS, INTERVIEW)
    return node(state)


def test_opening_takes_a_bank_question_with_provenance() -> None:
    """The bank slot question is asked; id and expected_points reach state."""
    llm = FakeLLMClient()

    result = _ask(_state(), llm)

    assert result["current_question_id"].startswith("be_junior_medium_")
    assert 3 <= len(result["current_expected_points"]) <= 5
    assert result["is_follow_up"] is False
    assert result["turn_count"] == 1
    assert result["current_question"].strip()  # non-empty question


def test_opening_prompt_carries_the_source_question_and_level_config() -> None:
    """The prompt includes the bank text, its points and the level semantics."""
    llm = FakeLLMClient()

    _ask(_state(), llm)

    call = llm.calls[0]
    assert call["variables"]["mode"] == "opening"
    assert call["variables"]["source_question"] in call["prompt"]
    assert "Points a good answer covers" in call["prompt"]
    assert LEVELS.levels["junior"].question_style in call["prompt"]
    assert LEVELS.difficulties["medium"].expected_reasoning in call["prompt"]


def test_asked_bank_questions_are_excluded() -> None:
    """Once a slot's question was asked, the next ask generates instead."""
    slot_ids = {
        q.id for q in get_questions(role="backend", level="junior",
                                    difficulty="medium",
                                    topic="programming_fundamentals")
    }
    assert slot_ids  # the slot must exist for this test to mean anything
    history = [
        Turn(question="asked before", answer="a", topic="programming_fundamentals",
             question_id=qid)
        for qid in slot_ids
    ]
    llm = FakeLLMClient()

    result = _ask(_state(history=history), llm)

    assert result["current_question_id"] == "generated"
    assert result["current_expected_points"] == []
    assert llm.calls[0]["variables"]["mode"] == "generate"


def test_missing_bank_file_falls_back_to_generation(monkeypatch) -> None:
    """A missing question bank logs a warning and generates, never crashes."""
    def _raise(*args, **kwargs):
        raise FileNotFoundError("no bank here")

    monkeypatch.setattr(ask_module, "get_questions", _raise)
    llm = FakeLLMClient()

    result = _ask(_state(), llm)

    assert result["current_question_id"] == "generated"
    assert llm.calls[0]["variables"]["mode"] == "generate"


def test_empty_llm_question_falls_back_to_bank_text(monkeypatch) -> None:
    """If the LLM rephrases to nothing, the verbatim bank question is asked."""
    class EmptyLLM(FakeLLMClient):
        def complete(self, prompt, variables=None):
            super().complete(prompt, variables)
            from llm.client import LLMResult, LLMUsage
            return LLMResult(text="  ",
                             usage=LLMUsage(model="fake", prompt_tokens=0,
                                            completion_tokens=0))

    llm = EmptyLLM()

    result = _ask(_state(), llm)

    assert result["current_question_id"].startswith("be_junior_medium_")
    assert result["current_question"].strip()  # the bank text, not blank


def test_llm_failure_with_bank_match_uses_bank_text(monkeypatch) -> None:
    """A transport error during rephrasing still yields the bank question."""

    class RaisingLLM(FakeLLMClient):
        def complete(self, prompt, variables=None):
            raise ConnectionError("boom")

    llm = RaisingLLM()

    result = _ask(_state(), llm)

    assert result["current_question_id"].startswith("be_junior_medium_")
    assert result["current_question"].strip()


def test_llm_failure_with_no_bank_match_uses_the_offline_template() -> None:
    """LLM down AND no bank slot -> deterministic prompts/ question, no crash.

    Hit live during a Groq outage on a resume skill topic (Day 3 demo).
    """

    class RaisingLLM(FakeLLMClient):
        def complete(self, prompt, variables=None):
            raise ConnectionError("boom")

    # "Rust" is not in the question bank for any role/level/difficulty
    state = _state(plan=["Rust"], current_topic="Rust")

    result = _ask(state, RaisingLLM())

    assert "core idea behind Rust" in result["current_question"]
    assert result["current_question_id"] == "generated"
    assert result["is_follow_up"] is False


def test_follow_up_dispatch_uses_the_followup_prompt() -> None:
    """decision=follow_up routes to the follow-up generator, not the bank."""
    last = Turn(
        question="q1",
        answer="I would add a composite index on the foreign key column",
        topic="programming_fundamentals",
        evaluation=EvaluatorOutput(
            scores={"correctness": 1, "depth": 2, "examples": 2, "clarity": 2},
            evidence_quotes=["composite index"],
            feedback="needs work",
            confidence=0.7,
            model_answer="model answer",
        ),
    )
    llm = FakeLLMClient()
    state = _state(history=[last], decision="follow_up", turn_count=1)

    result = _ask(state, llm)

    assert result["is_follow_up"] is True
    assert result["current_question_id"] == ""
    assert result["current_expected_points"] == []
    assert llm.calls[0]["variables"]["mode"] == "follow-up"
    # the follow-up prompt quotes the candidate's own words
    assert "composite index on the foreign key column" in llm.calls[0]["prompt"]
