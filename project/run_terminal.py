"""Terminal runner for the interview loop (Day 2: real loop, text only).

Usage:
    cd project
    python run_terminal.py [--verbose]

Pick a role, level and difficulty; answer each question in the console.
Answers may span multiple lines or be pasted code - submit with an empty
line (or /end); 'quit' on the first line stops early; typing 'end' as the
answer ends the interview cleanly after that turn. The interview ends after
max_main_questions (config/interview.yaml) and prints a score summary.

--verbose prints after every answer: the scores, the decision taken and the
reason for it. Normal mode shows only the conversation.
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid
from typing import Any

from langgraph.types import Command

from agent.config_loader import load_levels
from agent.graph import build_graph
from llm.client import get_llm_client
from memory.sqlite_store import SQLiteMemory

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
        "'quit' stops; 'end' finishes the interview:"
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


def _print_turn_detail(result: dict) -> None:
    """--verbose: scores for the last turn plus the decision and its reason."""
    history = result.get("history") or []
    last = history[-1] if history else None
    if last is not None and last.evaluation is not None:
        ev = last.evaluation
        breakdown = ", ".join(f"{k}={v}" for k, v in ev.scores.items())
        print(f"  [verbose] score: {ev.average():.1f}/5 ({breakdown})")
        print(f"  [verbose] feedback: {ev.feedback}")
    elif last is not None:
        print("  [verbose] score: not evaluated (empty answer or evaluator error)")
    decision = result.get("decision", "")
    reason = result.get("decision_reason", "")
    if decision:
        print(f"  [verbose] decision: {decision} - {reason}")


def run_interview(inputs: dict, verbose: bool = False) -> dict:
    """Drive the graph in the console until it ends; return final state values."""
    memory = SQLiteMemory()
    memory.create_session(
        session_id=inputs["session_id"],
        user_id=inputs["user_id"],
        role=inputs.get("role", ""),
        level=inputs.get("level", ""),
        difficulty=inputs.get("difficulty", ""),
    )
    graph = build_graph(memory=memory)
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
        if verbose:
            _print_turn_detail(result)
        question_number += 1
    final = graph.get_state(config).values
    print_summary(final)
    print_token_usage()
    _print_session_cost(memory, inputs["session_id"])
    return final


def print_summary(state: dict) -> None:
    """Print per-question scores and the end-of-interview summary.

    The summary covers the average per criterion and the topics covered,
    so the candidate leaves with a clear picture of the session.
    """
    history = state.get("history", [])
    print("\n" + "=" * 60)
    header = "INTERVIEW COMPLETE" if state.get("completed") else "INTERVIEW ENDED EARLY"
    print(header)
    print("=" * 60)
    averages: list[float] = []
    criterion_totals: dict[str, list[float]] = {}
    topics: list[str] = []
    for index, turn in enumerate(history, 1):
        evaluation = turn.evaluation
        suffix = " (follow-up)" if turn.is_follow_up else ""
        print(f"\nQ{index} [{turn.topic}]{suffix}")
        print(f"  Q: {turn.question}")
        if turn.topic not in topics:
            topics.append(turn.topic)
        if evaluation is None:
            print("  Score: not evaluated")
            continue
        averages.append(evaluation.average())
        breakdown = ", ".join(f"{k}={v}" for k, v in evaluation.scores.items())
        print(f"  Score: {evaluation.average():.1f}/5 ({breakdown})")
        print(f"  Feedback: {evaluation.feedback}")
        for criterion, value in evaluation.scores.items():
            criterion_totals.setdefault(criterion, []).append(float(value))
    print("\n--- Summary ---")
    if criterion_totals:
        per_criterion = ", ".join(
            f"{name} {sum(vals) / len(vals):.1f}"
            for name, vals in criterion_totals.items()
        )
        print(f"Average per criterion: {per_criterion}")
    if averages:
        print(f"Overall: {sum(averages) / len(averages):.1f}/5 "
              f"across {len(averages)} evaluated answers")
    print(f"Topics covered: {', '.join(topics) if topics else 'none'}")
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


def _print_session_cost(memory: SQLiteMemory, session_id: str) -> None:
    """Print evaluator-side token usage persisted to the DB."""
    cost = memory.get_session_cost(session_id)
    if cost["call_count"] == 0:
        return  # mock evaluator — nothing was logged
    print(f"Evaluator DB log: {cost['call_count']} calls | "
          f"{cost['total_prompt_tokens']} prompt + "
          f"{cost['total_completion_tokens']} completion tokens")


def main(argv: list[str] | None = None) -> None:
    """Ask for role, level and difficulty, then run one full interview."""
    configure_stdout()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run one mock interview in the terminal.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print scores and the decision after every answer",
    )
    args = parser.parse_args(argv)
    levels = load_levels()
    print("=== CrackRound mock interview (Day 2) ===")
    role = choose("Pick a role", ROLES)
    level = choose("Pick a level", list(levels.levels))
    difficulty = choose("Pick a difficulty", list(levels.difficulties))
    session_id = f"sess_{uuid.uuid4().hex[:8]}"
    inputs: dict[str, Any] = {
        "role": role,
        "level": level,
        "difficulty": difficulty,
        "user_id": USER_ID,
        "session_id": session_id,
    }
    print(f"\nuser_id={USER_ID} session_id={session_id}")
    run_interview(inputs, verbose=args.verbose)


if __name__ == "__main__":
    main()
