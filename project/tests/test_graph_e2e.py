"""End-to-end: the graph runs a full interview with the mock evaluator.

Day 3 adds the plan node: it asks the planner LLM once (the FakeLLM echoes
the default plan JSON), so the session opens with the easy warm-up on
programming_fundamentals. The Day-2 script still holds (backend/junior/medium):
  A1 SHORT   -> weak warm-up topic -> follow_up
  A2 MEDIUM  -> follow-up already used -> next_topic (warm-up avg 2.5 = weak)
  A3..A6 CLEAN -> avg 3.0, correctness 3 -> next_topic each time
  after A6, 5 main questions asked -> end

CLEAN is a 10-39 word answer whose character length makes the mock's
deterministic jitter land on scores {3,4,2,3}: average exactly 3.0 (not
weak) and correctness 3 (below the probe threshold) - a "safe" answer.
"""
from __future__ import annotations

from agent.graph import build_graph
from agent.mock_evaluator import MockEvaluator
from fakes import FakeLLMClient, run_scripted

LONG_ANSWER = " ".join(["answer"] * 50)      # >= 40 words -> high score
MEDIUM_ANSWER = " ".join(["example"] * 15)   # 10..39 words -> middle score
# Day 6: a scorable weak answer must clear the input guard's min_words, so
# this is 5 words (not 2); 18 chars keeps the mock jitter at avg 1.75.
SHORT_ANSWER = "hmm this is tricky"          # < 10 words  -> low score
CLEAN_ANSWER = " ".join(["example"] * 15) + " x"  # avg 3.0, correctness 3

# The full six-answer script described in the module docstring.
SCRIPT = [SHORT_ANSWER, MEDIUM_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER,
          CLEAN_ANSWER, CLEAN_ANSWER]


def _inputs() -> dict:
    return {
        "role": "backend",
        "level": "junior",
        "difficulty": "medium",
        "user_id": "test_user",
        "session_id": "test_session",
    }


def _run(answers: list[str]) -> tuple[dict, FakeLLMClient]:
    """Run the graph with scripted answers; return (final state, llm fake)."""
    llm = FakeLLMClient()
    graph = build_graph(llm=llm, evaluator=MockEvaluator())
    return run_scripted(graph, _inputs(), answers), llm


def test_full_interview_runs_end_to_end() -> None:
    """Six scripted answers produce a completed session with 5 main turns."""
    final, llm = _run(SCRIPT)

    assert final["completed"] is True
    mains = [t for t in final["history"] if not t.is_follow_up]
    follow_ups = [t for t in final["history"] if t.is_follow_up]
    assert len(final["history"]) == 6
    assert len(mains) == 5          # max_main_questions respected
    assert len(follow_ups) == 1     # exactly one follow-up in this script
    assert all(t.evaluation is not None for t in final["history"])
    assert final["user_id"] == "test_user"
    assert final["session_id"] == "test_session"
    # one planner call + one opening question per main turn + 2 follow-up
    # attempts (the answer-link check retries once) + 6 input-guard checks:
    # none of the scripted answers shares a content word with its question,
    # so every reply costs the one small LLM check - the FakeLLM's canned
    # verdict is accepted as valid.
    assert len(llm.calls) == 14
    assert llm.calls[0]["variables"]["mode"] == "plan"


def test_low_score_triggers_follow_up_referencing_the_answer() -> None:
    """The follow-up prompt contains answer #1 and is marked follow-up mode."""
    final, llm = _run(SCRIPT)

    assert final["history"][0].is_follow_up is False
    assert final["history"][1].is_follow_up is True
    follow_up_call = next(
        c for c in llm.calls if c["variables"].get("mode") == "follow-up"
    )
    assert SHORT_ANSWER in follow_up_call["prompt"]


def test_decision_reason_is_recorded_for_verbose_mode() -> None:
    """Every decide turn leaves a human-readable reason in the state."""
    final, _ = _run(SCRIPT)

    assert final["decision_reason"].strip()
    assert final["decision"] == "end"
    assert "5 main questions" in final["decision_reason"]


def test_weak_topic_is_recorded_from_low_average() -> None:
    """Only topic1 averages below the pass score (2.5); the rest sit at 3.0."""
    final, _ = _run(SCRIPT)

    assert final["weak_topics"] == ["programming_fundamentals"]
    assert final["scores"]["programming_fundamentals"] == 2.5


def test_question_provenance_from_bank_and_generated() -> None:
    """Bank hits store id + expected_points; bank misses are marked generated."""
    final, _ = _run(SCRIPT)

    first = final["history"][0]   # warm-up: the easy bank question for the topic
    assert first.question_id.startswith("be_junior_easy_")
    assert 3 <= len(first.expected_points) <= 5

    third = final["history"][2]   # data_structures/junior/medium: not in bank
    assert third.question_id == "generated"
    assert third.expected_points == []

    follow_up = final["history"][1]
    assert follow_up.question_id == ""  # follow-ups carry no bank id


def test_asked_questions_are_not_reused() -> None:
    """No bank id appears twice in the history (exclude_ids works)."""
    final, _ = _run(SCRIPT)

    bank_ids = [
        t.question_id
        for t in final["history"]
        if t.question_id and t.question_id != "generated"
    ]
    assert len(bank_ids) >= 3          # topics 1, 3, 4 came from the bank
    assert len(bank_ids) == len(set(bank_ids))


def test_empty_answer_is_skipped_and_interview_continues() -> None:
    """An empty answer is not evaluated, never followed up, and moves on.

    Day 6: the empty reply first earns ONE redirect and the same question
    again; the retry is what gets scored. The unevaluated empty turn stays
    in the transcript but never receives an invented score.
    """
    final, _ = _run(
        ["", CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER]
    )

    assert final["completed"] is True
    assert final["history"][0].answer == ""
    assert final["history"][0].evaluation is None
    assert final["history"][0].input_class == "empty"  # guard stamped the verdict
    assert final["history"][1].evaluation is not None  # the redirect retry scored
    assert all(t.is_follow_up is False for t in final["history"])
    assert final["weak_topics"] == []  # unevaluated topic1 cannot be weak


def test_i_dont_know_gets_one_hint_and_a_retry() -> None:
    """A short 'I don't know' gets ONE hint, then the same question is retried.

    Day 4: the candidate is not dropped for saying "I don't know" - they get
    one short hint (never two), retry the same question, and the interview
    then continues with the normal decide rules.
    """
    final, llm = _run(["I don't know", CLEAN_ANSWER, CLEAN_ANSWER,
                       CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER, CLEAN_ANSWER])

    assert final["completed"] is True
    hint_calls = [c for c in llm.calls if c["variables"].get("mode") == "hint"]
    assert len(hint_calls) == 1  # exactly one hint, never two
    retry = final["history"][1]
    assert retry.question == final["history"][0].question  # SAME question again
    assert retry.is_follow_up is False  # a retry, not a new follow-up question
    assert final["history"][0].evaluation is not None  # still scored
    assert final["weak_topics"] == ["programming_fundamentals"]


def test_typed_end_finishes_without_scoring_that_turn() -> None:
    """Answering 'end' completes the interview with no turn recorded."""
    final, _ = _run(["end"])

    assert final["completed"] is True
    assert final.get("history", []) == []  # no turn was recorded
    assert final["decision_reason"] == "candidate typed 'end'"
