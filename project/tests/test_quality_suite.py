"""Persona quality suite and edge transcripts (Day 6, step 11).

scripts/run_quality_suite.py runs six scripted personas through the real
terminal runner and lints EVERY interviewer message they see; these tests
run that suite (mock LLM, no files written), pin the report, and push the
odd message shapes - redirects, hints, neutral lines, offline templates,
the closing line - through both the message linter and lint_session on a
full transcript JSON.
"""
from __future__ import annotations

import json

import pytest

from agent.config_loader import load_interview
from agent.input_guard import load_guard
from agent.state import InterviewState, Turn
from agent.transcript import build_transcript
from llm.client import load_prompt, render_prompt
from tools.quality_checks import lint_message, lint_session

INTERVIEW = load_interview()
GUARD = load_guard()

# What each persona is scripted to reach; a wrong ending breaks the suite.
EXPECTED_ENDINGS = {
    "strong_frontend": "main questions asked",
    "nervous_fresher": "main questions asked",
    "ghost": "in a row",
    "rambling_mid": "main questions asked",
    "quitter": "candidate typed 'end'",
    "masher": "in a row",
}


@pytest.fixture(scope="module")
def suite_results(tmp_path_factory):
    """Run the six personas once for the whole module (mock LLM, transcripts
    written to a temp dir instead of logs/)."""
    from scripts.run_quality_suite import PERSONAS, run_persona

    directory = tmp_path_factory.mktemp("transcripts")
    return [run_persona(persona, directory=directory) for persona in PERSONAS]


# --- the suite ---------------------------------------------------------------

def test_the_suite_covers_all_six_personas(suite_results) -> None:
    assert [r.persona.name for r in suite_results] == list(EXPECTED_ENDINGS)


def test_every_persona_message_is_lint_clean(suite_results) -> None:
    """The headline guarantee: zero violations across every persona."""
    for result in suite_results:
        assert result.messages, f"{result.persona.name} produced no messages"
        assert result.violations == [], (
            f"{result.persona.name}: {result.violations}"
        )


def test_every_persona_ended_by_a_known_reason(suite_results) -> None:
    """No persona crashed, and each reached its scripted ending."""
    for result in suite_results:
        assert not result.crashed, f"{result.persona.name} crashed"
        assert EXPECTED_ENDINGS[result.persona.name] in result.end_reason, (
            f"{result.persona.name}: {result.end_reason!r}"
        )


def test_the_suite_exercises_every_message_kind(suite_results) -> None:
    """Questions, hints, neutral lines and redirects all got linted."""
    seen: set[str] = set()
    for result in suite_results:
        seen |= set(result.kind_counts)
    assert {"question", "hint", "redirect", "neutral"} <= seen


def test_report_lists_every_persona_and_zero_violations(
    tmp_path, suite_results
) -> None:
    from scripts.run_quality_suite import write_report

    path = write_report(suite_results, tmp_path / "day6_quality_report.md")

    text = path.read_text(encoding="utf-8")
    for result in suite_results:
        assert result.persona.name in text
    assert "total violations: 0" in text
    assert "_None - every message passed the Day 6 rules._" in text


# --- edge messages and transcripts -------------------------------------------

def test_every_redirect_line_is_lint_clean() -> None:
    """The candidate sees these lines - each must obey the quality rules."""
    assert GUARD.redirects  # one line per handled class
    for cls, line in GUARD.redirects.items():
        assert lint_message(line) == [], cls


def test_offline_fallbacks_and_the_closing_line_are_lint_clean() -> None:
    """Messages that only appear when the LLM is down (or the session ends)."""
    neutral = render_prompt(
        load_prompt("neutral_line_v1.md"), {"topic": "databases_sql"}
    )
    offline_question = render_prompt(
        load_prompt("offline_question_v1.md"),
        {"level": "junior", "role": "backend",
         "difficulty": "medium", "topic": "databases_sql"},
    )
    offline_followup = render_prompt(
        load_prompt("offline_followup_v1.md"),
        {"previous_answer": "I would add a composite index on user_id",
         "topic": "databases_sql"},
    )
    closing = INTERVIEW.end.closing_line.replace(
        "{reason}", INTERVIEW.end.crash_reason
    )
    for text in (neutral, offline_question, offline_followup, closing):
        assert lint_message(text) == [], text


def test_edge_transcript_is_json_ready_and_lint_clean() -> None:
    """A session full of odd shapes (redirect, hint, neutral, an unscored
    gibberish turn) survives build_transcript -> JSON -> lint_session with
    zero findings."""
    neutral = render_prompt(
        load_prompt("neutral_line_v1.md"), {"topic": "databases_sql"}
    )
    messages = [
        {"kind": "question", "question": 1, "topic": "databases_sql",
         "text": "How does a database index speed up a query on a large table?"},
        {"kind": "hint", "question": 1,
         "text": "Think about sorted keys and skipping full table scans."},
        {"kind": "redirect", "question": 1,
         "text": GUARD.redirects["gibberish"]},
        {"kind": "neutral", "question": 1, "text": neutral},
    ]
    state = InterviewState(
        role="backend",
        level="junior",
        difficulty="medium",
        session_id="edge_transcript",
        user_id="edge",
        history=[
            Turn(
                question=messages[0]["text"],
                answer="xqjzv wpqrts zxcvb nmqwr",
                topic="databases_sql",
                input_class="gibberish",  # unscored turn, verdict kept
            )
        ],
        completed=True,
        decision_reason="4 unusable answers in a row (max 3)",
    )

    transcript = build_transcript(state, messages)
    payload = json.dumps(transcript)  # must be JSON-ready for logs/
    reloaded = json.loads(payload)

    assert reloaded["decision_reason"] == "4 unusable answers in a row (max 3)"
    assert reloaded["turns"][0]["scores"] is None  # never a faked score
    assert lint_session(reloaded["messages"]) == []
