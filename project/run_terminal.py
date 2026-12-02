"""Terminal runner for the interview loop (Day 1: text only, no UI).

Usage:
    cd project
    python run_terminal.py

Pick a role, level and difficulty; answer each question in the console.
Answers may span multiple lines or be pasted code - submit with an empty
line (or /end); 'quit' on the first line stops early. The interview ends
after 5 questions (config/levels.yaml) and prints a score summary.
"""
from __future__ import annotations

import logging
import sys
import uuid

from langgraph.types import Command

from agent.graph import build_graph, load_levels_config
from llm.client import get_llm_client

USER_ID = "test_user"  # Day 1: single test user until login exists (Phase 2)

ROLES = ["backend", "frontend"]


def configure_stdout() -> None:
    """Make the Windows console tolerate Unicode from LLM output.

    Model replies often contain em-dashes/smart quotes that cp1252 cannot
    encode; without this the runner crashes mid-interview.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass  # stream does not support reconfigure (e.g. pytest capture)


def _stdin_has_pending() -> bool:
    """True while more console input is buffered (a multi-line paste in progress).

    Lets read_answer() swallow an entire pasted code block instead of letting
    its lines leak into the next question.
    """
    try:
        import msvcrt

        return bool(msvcrt.kbhit())
    except ImportError:
        return False  # non-Windows: an empty line always submits


def read_answer() -> str | None:
    """Read a possibly multi-line answer from the console.

    An empty line (or a line containing /end) submits the answer; 'quit' as
    the first line aborts the interview; buffered paste lines are drained so
    a pasted block becomes ONE answer. Returns None when the candidate quits.
    """
    print(
        "Your answer - empty line or /end submits; multi-line and pastes are fine; "
        "'quit' stops:"
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break  # Ctrl+Z / Ctrl+D submits what has been typed
        if not lines and line.strip().lower() in {"quit", "/quit"}:
            return None
        if line.strip() == "/end":
            break
        if line.strip() == "" and not _stdin_has_pending():
            break  # empty line submits, unless a paste is still arriving
        lines.append(line)
    return "\n".join(line.rstrip() for line in lines).strip("\n")


def choose(prompt_text: str, options: list[str]) -> str:
    """Print numbered options and return one validated choice."""
    while True:
        print(f"\n{prompt_text}")
        for index, option in enumerate(options, 1):
            print(f"  {index}. {option}")
        raw = input("> ").strip().lower()
        if raw in options:
            return raw
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print(f"Please pick one of: {', '.join(options)}")


def run_interview(inputs: dict) -> dict:
    """Drive the graph in the console until it ends; return final state values."""
    graph = build_graph()
    config = {"configurable": {"thread_id": inputs["session_id"]}}
    result = graph.invoke(inputs, config)
    question_number = 1
    while "__interrupt__" in result:
        question = result["__interrupt__"][0].value["question"]
        print(f"\n--- Question {question_number} ---")
        print(question)
        answer = read_answer()
        if answer is None:
            print("Ending the interview early.")
            break
        result = graph.invoke(Command(resume=answer), config)
        question_number += 1
    final = graph.get_state(config).values
    print_summary(final)
    print_token_usage()
    return final


def print_summary(state: dict) -> None:
    """Print per-question scores, feedback and the end-of-interview summary."""
    history = state.get("history", [])
    print("\n" + "=" * 60)
    header = "INTERVIEW COMPLETE" if state.get("completed") else "INTERVIEW ENDED EARLY"
    print(header)
    print("=" * 60)
    averages: list[float] = []
    for index, turn in enumerate(history, 1):
        evaluation = turn.evaluation
        suffix = " (follow-up)" if turn.is_follow_up else ""
        print(f"\nQ{index} [{turn.topic}]{suffix}")
        print(f"  Q: {turn.question}")
        if evaluation is None:
            print("  Score: not evaluated")
            continue
        averages.append(evaluation.average())
        breakdown = ", ".join(f"{k}={v}" for k, v in evaluation.scores.items())
        print(f"  Score: {evaluation.average():.1f}/5 ({breakdown})")
        print(f"  Feedback: {evaluation.feedback}")
    if averages:
        print(f"\nOverall: {sum(averages) / len(averages):.1f}/5 "
              f"across {len(averages)} answers")
    weak = state.get("weak_topics", [])
    print(f"Weak topics: {', '.join(weak) if weak else 'none below the pass score'}")
    print(f"Session: user_id={state.get('user_id')} "
          f"session_id={state.get('session_id')}")


def print_token_usage() -> None:
    """Print total token usage for this session (logged per call as well)."""
    usage_log = get_llm_client().usage_log
    prompt_total = sum(u.prompt_tokens for u in usage_log)
    completion_total = sum(u.completion_tokens for u in usage_log)
    print(f"LLM calls: {len(usage_log)} | tokens: "
          f"{prompt_total} prompt + {completion_total} completion")


def main() -> None:
    """Ask for role, level and difficulty, then run one full interview."""
    configure_stdout()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    config = load_levels_config()
    print("=== CrackRound mock interview (Day 1) ===")
    role = choose("Pick a role", ROLES)
    level = choose("Pick a level", list(config["levels"]))
    difficulty = choose("Pick a difficulty", list(config["difficulties"]))
    session_id = f"sess_{uuid.uuid4().hex[:8]}"
    inputs = {
        "role": role,
        "level": level,
        "difficulty": difficulty,
        "user_id": USER_ID,
        "session_id": session_id,
    }
    print(f"\nuser_id={USER_ID} session_id={session_id}")
    run_interview(inputs)


if __name__ == "__main__":
    main()
