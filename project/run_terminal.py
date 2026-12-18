"""Terminal runner for the interview loop (Day 3: resume-aware planning).

Usage:
    cd project
    python run_terminal.py [--verbose] [--user-id ID] [--resume FILE | --resume-json FILE]

Pick a role, level and difficulty; answer each question in the console.
Answers may span multiple lines or be pasted code - submit with an empty
line (or /end); 'quit' on the first line stops early; typing 'end' as the
answer ends the interview cleanly after that turn. The interview also ends
after max_main_questions, after end.max_minutes of wall-clock time, or after
end.max_skips unusable answers in a row (config/interview.yaml). Whatever
the end reason, the runner prints ONE closing line and still saves memory,
the transcript and the score summary - and if anything unexpected breaks
mid-interview (LLM, evaluator, Ctrl+C), it stops with that same friendly
line instead of a stack trace.

Resume input:
    --resume FILE       plain-text resume, analyzed by RESUME_ANALYZER
                        (mock in .env, Dev B's analyzer when RESUME_ANALYZER=real).
                        PDF/DOCX need Dev B's parser, which has not merged yet -
                        use a .txt resume or --resume-json instead.
    --resume-json FILE  an already-parsed ResumeAnalysis JSON
                        (data/sample_resumes/*.json are exactly this shape).

--verbose prints the plan and its rationale before the first question, then
after every answer the scores, the decision taken and its reason, plus the
difficulty controller's verdict and the difficulty now in use. Normal mode
shows only the conversation. --user-id picks whose memory the session reads
and writes: two sessions with the same user id chain their weak topics.
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from agent.config_loader import load_interview, load_levels
from agent.graph import build_graph
from agent.resume_contract import ResumeAnalysis
from agent.session_memory import (
    build_memory,
    save_session_answers,
    session_weak_topics,
)
from agent.transcript import save_transcript
from llm.client import get_llm_client

USER_ID = "test_user"  # Day 1: single test user until login exists (Phase 2)

ROLES = ["backend", "frontend"]

logger = logging.getLogger("run_terminal")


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


def read_resume_text(path: Path) -> str:
    """Plain-text resume for the analyze_resume node.

    PDF/DOCX extraction belongs to Dev B's tools/resume_parser.py, which has
    not merged yet, so those formats fail loudly instead of reading garbage.
    """
    if path.suffix.lower() in {".pdf", ".docx"}:
        raise SystemExit(
            f"{path.suffix} input needs Dev B's tools/resume_parser.py (not "
            "merged yet): pass a .txt resume with --resume, or a parsed "
            "analysis with --resume-json."
        )
    if not path.is_file():
        raise SystemExit(f"Resume file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def resume_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """State inputs for the chosen resume flag ({} when none was given)."""
    if getattr(args, "resume_json", None):
        path = Path(args.resume_json)
        if not path.is_file():
            raise SystemExit(f"Resume JSON not found: {path}")
        try:
            analysis = ResumeAnalysis.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except Exception as exc:  # noqa: BLE001 - surface a clean config error
            raise SystemExit(f"{path} is not a valid ResumeAnalysis JSON: {exc}") from exc
        return {"resume_analysis": analysis}
    if getattr(args, "resume", None):
        return {"resume_summary": read_resume_text(Path(args.resume))}
    return {}


def _print_plan(state: dict) -> None:
    """--verbose: the plan the planner produced, item by item, plus its rationale."""
    plan = state.get("interview_plan")
    if plan is None:
        print("  [verbose] no plan recorded")
        return
    print("  [verbose] plan:")
    for index, item in enumerate(plan.items, 1):
        project = f" (project: {item.project_ref})" if item.project_ref else ""
        print(
            f"    {index}. [{item.kind}] {item.topic} @ {item.target_difficulty}, "
            f"follow-ups <= {item.max_followups}{project}"
        )
    print(f"  [verbose] rationale: {plan.rationale}")


def _print_plan_coverage(state: dict) -> None:
    """End of the run: which planned items were asked, and which projects came up."""
    plan = state.get("interview_plan")
    if plan is None:
        return
    history = state.get("history", [])
    asked: dict[str, int] = {}
    for turn in history:
        if not turn.is_follow_up:
            asked[turn.topic] = asked.get(turn.topic, 0) + 1
    print("\n--- Plan coverage ---")
    for item in plan.items:
        count = asked.get(item.topic, 0)
        detail = f"asked {count}x" if count else "NOT asked"
        project = f" -> {item.project_ref}" if item.project_ref else ""
        print(f"  [{item.kind}] {item.topic} @ {item.target_difficulty}: {detail}{project}")
    analysis = state.get("resume_analysis")
    if analysis is None:
        return
    discussed = [
        project.name
        for project in analysis.projects
        if any(project.name.lower() in turn.question.lower() for turn in history)
    ]
    print(
        "Resume projects discussed: "
        + (", ".join(discussed) if discussed else "none")
    )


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
    controller = result.get("adapt_decision", "")
    if controller:
        live = result.get("current_difficulty") or result.get("difficulty", "")
        print(f"  [verbose] controller: {controller} (difficulty: {live})")


def run_interview(inputs: dict, verbose: bool = False) -> dict:
    """Drive the graph in the console until it ends; return final state values."""
    memory = build_memory()  # MEMORY=mock|sqlite (Day 4)
    if hasattr(memory, "create_session"):
        memory.create_session(
            session_id=inputs["session_id"],
            user_id=inputs["user_id"],
            role=inputs.get("role", ""),
            level=inputs.get("level", ""),
            difficulty=inputs.get("difficulty", ""),
        )
    graph = build_graph(memory=memory)
    config = {"configurable": {"thread_id": inputs["session_id"]}}
    question_number = 1
    first_payload = True  # a hint/redirect retries the current question
    messages: list[dict] = []  # every interviewer line the candidate saw
    quit_early = False  # candidate typed 'quit' instead of finishing
    crashed = False  # Day 6: an unexpected problem stopped the interview
    # Day 6 resilience: any failure here (LLM client, graph node, Ctrl+C)
    # ends the interview gracefully - one friendly line, no stack trace -
    # and the memory/transcript/summary saves below still run.
    try:
        result = graph.invoke(inputs, config)
        if verbose:
            _print_plan(result)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            hint_text = payload.get("hint", "")
            redirect_text = payload.get("redirect", "")
            if hint_text:
                # Day 4: a hint interrupt retries the SAME question.
                print(f"\nHint (question {question_number}):")
                print(hint_text)
                print("Try that question again:")
                messages.append(
                    {"kind": "hint", "question": question_number, "text": hint_text}
                )
            elif redirect_text:
                # Day 6: an unusable answer gets one redirect, then the SAME
                # question again (never the same redirect twice).
                print(f"\nNote (question {question_number}):")
                print(redirect_text)
                print("Try that question again:")
                messages.append(
                    {"kind": "redirect", "question": question_number, "text": redirect_text}
                )
            else:
                # Only a NEW question advances the counter: hints and redirects
                # stay on the number of the question they retry.
                if not first_payload:
                    question_number += 1
                first_payload = False
                print(f"\n--- Question {question_number} ---")
                print(payload["question"])
                messages.append(
                    {
                        "kind": "question",
                        "question": question_number,
                        "topic": payload.get("topic", ""),
                        "text": payload["question"],
                    }
                )
            answer = read_answer()
            if answer is None:
                # 'quit': stop the loop; the single closing line comes after it.
                quit_early = True
                break
            result = graph.invoke(Command(resume=answer), config)
            neutral = result.get("neutral_line", "")
            if neutral:
                print(neutral)
                messages.append(
                    {"kind": "neutral", "question": question_number, "text": neutral}
                )
            if verbose:
                _print_turn_detail(result)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - friendly stop
        # One short line on the log (full detail at DEBUG), never a traceback
        # on the candidate's screen.
        logger.warning("Interview stopped by an unexpected problem: %s", exc)
        logger.debug("Interview failure detail", exc_info=True)
        crashed = True
    try:
        final = graph.get_state(config).values
    except Exception as exc:  # noqa: BLE001 - even the checkpoint can be gone
        logger.warning("Could not read the final session state (%s); saving nothing", exc)
        final = {}
        crashed = True
    # Day 6: exactly one closing line for ANY end reason (typed 'end',
    # quit, question/time limit, too many skips, crash), before anything is saved.
    _print_closing_line(final, quit_early=quit_early, crashed=crashed)
    saved = save_session_answers(memory, final)  # best-effort, never raises
    if hasattr(memory, "complete_session"):
        memory.complete_session(inputs["session_id"])
    transcript_path = save_transcript(final, messages)  # best-effort, never raises
    weak = session_weak_topics(final, load_interview().weak_topic_threshold)
    if saved:
        print(f"\nSaved {saved} answers to memory for user {inputs['user_id']}.")
    if transcript_path:
        print(f"Transcript saved: {transcript_path}")
    print_summary(final, weak_topics=weak)
    print_token_usage()
    _print_session_cost(memory, inputs["session_id"])
    return final


def _print_closing_line(
    state: dict, quit_early: bool = False, crashed: bool = False
) -> None:
    """Print the ONE closing line for this session's end reason.

    The wording lives in config/interview.yaml (end.closing_line) with a
    {reason} placeholder filled from decide's final decision_reason - so
    every end path (typed 'end', quit, time limit, question limit, too many
    skips, unexpected crash) says why it stopped, in a single line, before
    anything is saved. quit/crash reasons come from end.quit_reason and
    end.crash_reason.
    """
    end = load_interview().end
    if crashed:
        reason = end.crash_reason
    elif quit_early:
        reason = end.quit_reason
    else:
        reason = str(state.get("decision_reason") or "session complete")
    line = end.closing_line.replace("{reason}", reason)
    print(f"\n{line}")


def print_summary(state: dict, weak_topics: list[str] | None = None) -> None:
    """Print per-question scores and the end-of-interview summary.

    The summary covers the average per criterion and the topics covered,
    so the candidate leaves with a clear picture of the session.
    ``weak_topics`` are this session's topics below weak_topic_threshold
    (config/interview.yaml), computed by agent/session_memory.py.
    Day 4 adds the difficulty path taken and the weak topics carried into
    this plan from earlier sessions of the same user.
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
            # Day 6: the guard records why an answer never got a score.
            why = f" - unusable answer: {turn.input_class}" if turn.input_class else ""
            print(f"  Score: not evaluated{why}")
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
    weak = weak_topics if weak_topics is not None else state.get("weak_topics", [])
    print(f"Weak topics: {', '.join(weak) if weak else 'none below the pass score'}")
    carried = state.get("carried_weak_topics", [])
    print(
        "Weak topics carried from earlier sessions: "
        + (", ".join(carried) if carried else "none")
    )
    _print_difficulty_path(state)
    _print_plan_coverage(state)
    print(f"Session: user_id={state.get('user_id')} "
          f"session_id={state.get('session_id')}")


def _print_difficulty_path(state: dict) -> None:
    """End of the run: where the difficulty started and every move it made."""
    changes = state.get("difficulty_history", [])
    path = [state.get("difficulty", "?")] + [change.new for change in changes]
    if not changes:
        print(f"Difficulty path: {path[0]} (unchanged)")
        return
    print(f"Difficulty path: {' -> '.join(path)}")


def print_token_usage() -> None:
    """Print total token usage for this session (logged per call as well)."""
    usage_log = get_llm_client().usage_log
    prompt_total = sum(u.prompt_tokens for u in usage_log)
    completion_total = sum(u.completion_tokens for u in usage_log)
    print(f"LLM calls: {len(usage_log)} | tokens: "
          f"{prompt_total} prompt + {completion_total} completion")


def _print_session_cost(memory: object, session_id: str) -> None:
    """Print evaluator-side token usage persisted to the DB (no-op for the mock)."""
    if not hasattr(memory, "get_session_cost"):
        return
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
        help="print the plan before the interview, scores and decisions after each answer",
    )
    parser.add_argument(
        "--user-id",
        default=USER_ID,
        metavar="ID",
        help="user id for memory; weak topics chain across its sessions "
        "(default: %(default)s)",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        metavar="FILE",
        help="plain-text resume; analyzed by RESUME_ANALYZER (mock or Dev B's real analyzer)",
    )
    resume_group.add_argument(
        "--resume-json",
        metavar="FILE",
        help="already-parsed ResumeAnalysis JSON, e.g. data/sample_resumes/*.json",
    )
    args = parser.parse_args(argv)
    levels = load_levels()
    print("=== CrackRound mock interview (Day 3: resume planning) ===")
    # Day 6 (bug #1): Ctrl+C / Ctrl+D at the menu must exit with one
    # friendly config line, never an EOFError/KeyboardInterrupt traceback.
    try:
        role = choose("Pick a role", ROLES)
        level = choose("Pick a level", list(levels.levels))
        difficulty = choose("Pick a difficulty", list(levels.difficulties))
    except (EOFError, KeyboardInterrupt):
        print("\n" + load_interview().end.menu_abort_line)
        raise SystemExit(1) from None
    session_id = f"sess_{uuid.uuid4().hex[:8]}"
    inputs: dict[str, Any] = {
        "role": role,
        "level": level,
        "difficulty": difficulty,
        "user_id": args.user_id,
        "session_id": session_id,
    }
    inputs.update(resume_inputs(args))
    if inputs.get("resume_analysis") is not None:
        analysis = inputs["resume_analysis"]
        print(
            f"Resume: {len(analysis.skills)} skills, "
            f"{len(analysis.projects)} projects ({args.resume_json})"
        )
    elif inputs.get("resume_summary"):
        print(f"Resume: text loaded from {args.resume} (analyzed at start)")
    print(f"\nuser_id={args.user_id} session_id={session_id}")
    run_interview(inputs, verbose=args.verbose)


if __name__ == "__main__":
    main()
