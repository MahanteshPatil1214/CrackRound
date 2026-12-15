"""Follow-up generation: type selection, answer-link check, regenerate once (Task 4)."""
from __future__ import annotations

import logging

from agent.config_loader import load_interview
from agent.contracts import EvaluatorOutput
from agent.followup import (
    FOLLOWUP_TYPES,
    generate_followup,
    has_link,
    select_followup_type,
)
from llm.client import LLMResult, LLMUsage

INTERVIEW = load_interview()
NGRAM = INTERVIEW.follow_up.link_ngram  # 3


def _evaluation(correctness: int) -> EvaluatorOutput:
    """Valid evaluation with the given correctness score."""
    return EvaluatorOutput(
        scores={"correctness": correctness, "depth": 3, "examples": 3, "clarity": 3},
        evidence_quotes=["the candidate said this"],
        feedback="specific feedback",
        confidence=0.8,
        model_answer="model answer",
    )


class ScriptedLLM:
    """Returns canned follow-up texts in order and records every call."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls: list[dict] = []

    def complete(self, prompt: str, variables: dict | None = None) -> LLMResult:
        self.calls.append({"prompt": prompt, "variables": dict(variables or {})})
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResult(
            text=text,
            usage=LLMUsage(model="scripted", prompt_tokens=0, completion_tokens=0),
        )


def _generate(llm, *, answer: str, difficulty: str = "medium",
              correctness: int = 3) -> str:
    """Run generate_followup with the shipped interview config."""
    return generate_followup(
        llm,
        role="backend",
        level="junior",
        level_description="1-3 years experience",
        difficulty=difficulty,
        difficulty_edge_cases="one edge case",
        topic="databases_sql",
        question="What is an index?",
        answer=answer,
        evaluation=_evaluation(correctness),
        expected_points=["B-tree keeps keys sorted", "indexes speed up reads"],
        interview=INTERVIEW,
    )


# --- has_link ---------------------------------------------------------------

def test_link_accepts_shared_phrase() -> None:
    """A follow-up quoting the answer passes the link check (3-word phrase)."""
    answer = "I would add a composite index on the foreign key"
    follow_up = "You said add a composite index - would that help a join too?"

    assert has_link(follow_up, answer, NGRAM) is True


def test_link_rejects_unrelated_follow_up() -> None:
    """A generic follow-up with no words from the answer fails the check."""
    answer = "The database locks rows until the transaction commits"
    follow_up = "Can you tell me more about caching strategies in general?"

    assert has_link(follow_up, answer, NGRAM) is False


def test_link_passes_for_short_answers() -> None:
    """Answers shorter than the N-gram cannot block the interview."""
    assert has_link("Anything else?", "No idea", NGRAM) is True


def test_link_rejects_empty_follow_up() -> None:
    """An empty follow-up always fails, even against a short answer."""
    assert has_link("", "short answer", NGRAM) is False


# --- select_followup_type ---------------------------------------------------

def test_wrong_answer_gets_correct_gently() -> None:
    """Correctness at or below the threshold -> correct_gently."""
    answer = " ".join(["word"] * 30)
    assert select_followup_type(answer, _evaluation(1), "medium",
                                INTERVIEW.follow_up) == "correct_gently"
    assert select_followup_type(answer, _evaluation(2), "hard",
                                INTERVIEW.follow_up) == "correct_gently"


def test_vague_answer_gets_clarify() -> None:
    """A short answer -> clarify, even when the score is mid-range."""
    assert select_followup_type("It was fine somehow", _evaluation(3), "medium",
                                INTERVIEW.follow_up) == "clarify"


def test_hard_difficulty_gets_edge_case() -> None:
    """On hard difficulty a decent answer is pushed with an edge case."""
    answer = " ".join(["word"] * 30)
    assert select_followup_type(answer, _evaluation(3), "hard",
                                INTERVIEW.follow_up) == "edge_case"


def test_strong_answer_gets_probe_deeper() -> None:
    """Correctness >= probe_min on easy/medium -> probe_deeper."""
    answer = " ".join(["word"] * 30)
    assert select_followup_type(answer, _evaluation(5), "easy",
                                INTERVIEW.follow_up) == "probe_deeper"


def test_all_four_types_are_selectable() -> None:
    """The four documented follow-up types are all reachable."""
    assert set(FOLLOWUP_TYPES) == {"clarify", "probe_deeper", "correct_gently",
                                   "edge_case"}


# --- generate_followup ------------------------------------------------------

def test_generate_returns_linked_follow_up_in_one_call() -> None:
    """A linked first attempt is accepted without a retry."""
    answer = "I would add a composite index on the foreign key column"
    llm = ScriptedLLM(["You said add a composite index - would covering help?"])

    result = _generate(llm, answer=answer)

    assert "composite index" in result
    assert len(llm.calls) == 1


def test_unlinked_follow_up_regenerates_once() -> None:
    """An unlinked attempt triggers exactly one retry that sees the failure."""
    answer = "The database locks rows until the transaction commits here"
    llm = ScriptedLLM([
        "What do you think about load balancers in general?",
        "You said locks rows until commit - what happens on deadlock?",
    ])

    result = _generate(llm, answer=answer)

    assert len(llm.calls) == 2
    assert "locks rows until commit" in result
    # the retry prompt shows the rejected attempt (rule 6 of the prompt)
    assert llm.calls[1]["variables"]["previous_followup"].startswith("What do you")


def test_both_attempts_unlinked_still_returns_without_crashing(
    caplog,
) -> None:
    """After one failed retry the interview gets the attempt plus a warning."""
    answer = "The database locks rows until the transaction commits here"
    llm = ScriptedLLM(["Generic question one?", "Generic question two?"])

    with caplog.at_level(logging.WARNING, logger="agent.followup"):
        result = _generate(llm, answer=answer)

    assert len(llm.calls) == 2          # exactly one retry, never more
    assert result == "Generic question two?"
    assert "still does not reference" in caplog.text


def test_lint_flagged_follow_up_regenerates_once() -> None:
    """A LINKED attempt the linter flags is regenerated exactly once.

    The link check passes both attempts, so the retry is driven purely by
    the Day-6 linter (praise in a neutral interviewer message).
    """
    answer = "The database locks rows until the transaction commits here"
    llm = ScriptedLLM([
        "You said locks rows until commit - great job! What next?",
        "You said locks rows until commit - what happens on deadlock?",
    ])

    result = _generate(llm, answer=answer)

    assert len(llm.calls) == 2
    assert "great job" not in result.lower()
    assert "rejected by a quality check" in llm.calls[1]["prompt"]
    assert "generic_praise" in llm.calls[1]["prompt"]
    assert llm.calls[1]["variables"]["previous_followup"].startswith("You said locks")


def test_offline_followup_quotes_a_short_excerpt_of_a_pasted_essay() -> None:
    """The deterministic follow-up quotes quote_max_words, staying under the
    linter's too_long cap even when the candidate pasted 60 words."""
    from tools.quality_checks import load_quality

    answer = " ".join(["word"] * 60)

    result = _generate(RaisingLLM(), answer=answer)

    quoted = " ".join(["word"] * INTERVIEW.follow_up.quote_max_words)
    assert quoted in result                          # their words, verbatim
    assert len(result.split()) < load_quality().max_words


def test_prompt_contains_the_answer_and_expected_points() -> None:
    """The follow-up prompt feeds the answer, scores and expected points."""
    answer = "I would add a composite index on the foreign key column"
    llm = ScriptedLLM(["You said composite index - would covering help?"])

    _generate(llm, answer=answer)

    prompt = llm.calls[0]["prompt"]
    assert answer in prompt
    assert "B-tree keeps keys sorted" in prompt
    assert "correctness=3" in prompt


def test_followup_prompt_file_states_the_key_rules() -> None:
    """The live follow-up prompt (followup_v2.md) carries the rules: one
    question, no praise, no answer reveal, must reference the candidate's
    words, neutral acknowledgements only."""
    from agent.followup import FOLLOWUP_PROMPT_FILE
    from llm.client import load_prompt

    text = load_prompt(FOLLOWUP_PROMPT_FILE).lower()

    assert "exactly one question" in text
    assert "great answer" in text      # ban list quoted so the LLM can avoid it
    assert "do not reveal" in text
    assert "up to 10 words" in text or "quote a short phrase" in text
    assert "neutral acknowledgement" in text


# --- LLM-unavailable fallbacks ---------------------------------------------

class RaisingLLM:
    """A provider that is down (connection error on every call)."""

    def complete(self, prompt: str, variables: dict | None = None) -> LLMResult:
        raise ConnectionError("provider is down")


def test_llm_failure_falls_back_to_the_offline_template(caplog) -> None:
    """A dead LLM still yields a follow-up quoting the answer, never a crash."""
    answer = "I would add a composite index on the foreign key column"

    with caplog.at_level(logging.WARNING, logger="agent.followup"):
        result = _generate(RaisingLLM(), answer=answer)

    assert "composite index" in result        # quotes the candidate's words
    assert "databases_sql" in result          # stays on the topic
    assert "offline" in caplog.text


def test_empty_llm_follow_ups_fall_back_to_the_offline_template() -> None:
    """Two blank replies -> deterministic template, not an empty question."""
    answer = "The database locks rows until the transaction commits here"

    result = _generate(ScriptedLLM(["", ""]), answer=answer)

    assert "locks rows until the transaction commits" in result


def test_offline_provider_renders_its_followup_template() -> None:
    """LLM_PROVIDER=offline fills every placeholder of offline_followup_v1.md."""
    from llm.client import LLMClient

    result = _generate(
        LLMClient(provider="offline", model="stub"),
        answer="I would add a composite index on the foreign key column",
    )

    assert "composite index" in result
