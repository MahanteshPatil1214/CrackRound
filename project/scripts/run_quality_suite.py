"""Day 6 persona quality suite: six scripted candidates, every message linted.

Six personas with different answer styles run through the REAL terminal
runner (mock LLM and mock evaluator by default - deterministic and free;
pass --real to use the configured provider). Every interviewer message a
persona sees - questions, follow-ups, hints, neutral lines and redirects -
is linted against config/quality.yaml (word cap, one question per message,
no praise, no answer leaks), and the results are written to
docs/day6_quality_report.md.

Usage:
    cd project
    python scripts/run_quality_suite.py            # mock LLM (default)
    python scripts/run_quality_suite.py --real     # configured provider
    python scripts/run_quality_suite.py --report PATH

Exit code 0 when every persona ran and every message passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import io
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))

import run_terminal as rt  # noqa: E402
from agent.config_loader import load_interview  # noqa: E402
from agent.graph import build_graph  # noqa: E402
from agent.mock_evaluator import MockEvaluator  # noqa: E402
from agent.mock_memory import MockMemory  # noqa: E402
from agent.resume_contract import ResumeAnalysis  # noqa: E402
from fakes import FakeLLMClient  # noqa: E402
from tools.quality_checks import lint_message  # noqa: E402

REPORT_PATH = PROJECT_ROOT / "docs" / "day6_quality_report.md"
RESUME_PATH = PROJECT_ROOT / "data" / "sample_resumes" / "junior_frontend.json"

# Answer styles shared by the personas (content only has to be a plausible
# answer; scoring comes from the mock evaluator).
LONG_ANSWER = " ".join(
    [
        "A database index keeps keys sorted so lookups skip full table scans",
        "and stay fast as the table grows, at the cost of slower writes",
        "because every insert also updates the index structure",
    ]
)
RAMBLING_ANSWER = " ".join(["answer"] * 401)  # over the guard's word cap
MASH = "xqjzv wpqrts zxcvb nmqwr plmtk"  # keyboard mash -> gibberish
SHORT_ANSWERS = (
    "I think indexes help",
    "maybe caching",
    "I don't know",
    "not sure",
    "it depends",
)
STRONG_ANSWERS = (
    "An index is a sorted structure that lets the engine skip full table "
    "scans, so reads stay fast as the table grows, while writes get slower "
    "because the index must be updated too.",
    "I would cache the result with a short TTL and invalidate on write, so "
    "the database is hit only when the cache misses.",
    "The thread switch is cheaper than a process switch because threads "
    "share one address space, so a crash in one thread affects the process.",
    "I would add a composite index on (user_id, created_at) and paginate "
    "with a cursor instead of offset, which stays fast on large tables.",
    "A queue decouples the producers from the workers, so a traffic spike "
    "is absorbed by the backlog instead of overwhelming the service.",
    "I would validate input at the boundary, use parameterised queries to "
    "prevent injection, and keep secrets out of the repository.",
    "The trade-off is consistency versus availability: under a partition I "
    "would pick availability for reads and reconcile the writes later.",
)


@dataclass(frozen=True)
class Persona:
    """One scripted candidate: who they are and how they answer."""

    name: str
    blurb: str
    role: str
    level: str
    difficulty: str
    answers: tuple[str, ...]
    resume_json: Path | None = None

    def input_queue(self) -> list[str]:
        """Flatten answers into input() lines: text + empty submit per answer."""
        queue: list[str] = []
        for answer in self.answers:
            queue.extend([""] if answer == "" else [answer, ""])
        return queue


PERSONAS: tuple[Persona, ...] = (
    Persona(
        name="strong_frontend",
        blurb="confident answers, resume-backed plan (follow-ups expected)",
        role="frontend",
        level="junior",
        difficulty="medium",
        answers=STRONG_ANSWERS * 3,
        resume_json=RESUME_PATH,
    ),
    Persona(
        name="nervous_fresher",
        blurb="short and vague answers (hint and neutral lines expected)",
        role="backend",
        level="fresher",
        difficulty="easy",
        answers=SHORT_ANSWERS * 4,
    ),
    Persona(
        name="ghost",
        blurb="submits empty answers (redirect lines, skip limit expected)",
        role="backend",
        level="junior",
        difficulty="medium",
        answers=("",) * 12,
    ),
    Persona(
        name="rambling_mid",
        blurb="400-word answers over the guard's cap (truncation, probes)",
        role="backend",
        level="mid",
        difficulty="hard",
        answers=(RAMBLING_ANSWER,) * 12,
    ),
    Persona(
        name="quitter",
        blurb="two answers then 'end' (clean exit and closing line)",
        role="frontend",
        level="fresher",
        difficulty="medium",
        answers=(STRONG_ANSWERS[0], STRONG_ANSWERS[1], "end"),
    ),
    Persona(
        name="masher",
        blurb="keyboard mash (gibberish redirects, skip limit expected)",
        role="backend",
        level="junior",
        difficulty="hard",
        answers=(MASH,) * 12,
    ),
)


@dataclass
class PersonaResult:
    """What one persona produced, ready for the report."""

    persona: Persona
    messages: list[dict] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    final: dict = field(default_factory=dict)

    @property
    def kind_counts(self) -> Counter:
        return Counter(message["kind"] for message in self.messages)

    @property
    def end_reason(self) -> str:
        return str(self.final.get("decision_reason") or "")

    @property
    def crashed(self) -> bool:
        return self.end_reason == load_interview().end.crash_reason


def run_persona(
    persona: Persona, *, real: bool = False, directory: Path | None = None
) -> PersonaResult:
    """Run one persona through run_interview and lint every message seen.

    The runner's graph/memory/transcript/input seams are patched for the
    duration of the run (and always restored): mock LLM unless ``real``,
    transcript files written to ``directory`` (default: logs/transcripts/).
    """
    from llm.client import get_llm_client

    llm = get_llm_client() if real else FakeLLMClient()
    result = PersonaResult(persona=persona)
    saved = (rt.build_graph, rt.build_memory, rt.save_transcript,
             rt._stdin_has_pending, builtins.input)
    queue = persona.input_queue()

    def _capture(state, messages):
        result.messages = list(messages)
        return saved[2](state, messages, directory=directory)

    def _input(prompt: str = "") -> str:
        # Over-provisioned scripts end here; empty answers end the session
        # via the skip limit instead of ever raising out of the runner.
        return queue.pop(0) if queue else ""

    rt.build_graph = lambda **kwargs: build_graph(
        llm=llm, evaluator=MockEvaluator()
    )
    rt.build_memory = MockMemory
    rt.save_transcript = _capture
    rt._stdin_has_pending = lambda: False
    builtins.input = _input
    try:
        inputs = {
            "role": persona.role,
            "level": persona.level,
            "difficulty": persona.difficulty,
            "user_id": "quality_suite",
            "session_id": f"quality_{persona.name}",
        }
        if persona.resume_json is not None:
            inputs["resume_analysis"] = ResumeAnalysis.model_validate(
                json.loads(persona.resume_json.read_text(encoding="utf-8"))
            )
        with contextlib.redirect_stdout(io.StringIO()):
            result.final = rt.run_interview(inputs)
    finally:
        (rt.build_graph, rt.build_memory, rt.save_transcript,
         rt._stdin_has_pending, builtins.input) = saved

    for index, message in enumerate(result.messages, 1):
        for violation in lint_message(message["text"]):
            result.violations.append(
                f"message {index} ({message['kind']}): {violation} - "
                f"{message['text'][:70]!r}"
            )
    if result.crashed:
        result.violations.append("session ended with the crash reason")
    if not result.messages:
        result.violations.append("session produced no interviewer messages")
    return result


def write_report(results: list[PersonaResult], path: Path) -> Path:
    """Write docs/day6_quality_report.md for this run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total_messages = sum(len(r.messages) for r in results)
    total_violations = sum(len(r.violations) for r in results)
    lines = [
        "# Day 6 persona quality report",
        "",
        "Generated by `scripts/run_quality_suite.py`: six personas through "
        "the real terminal runner (mock LLM + mock evaluator; `--real` "
        "reruns against the configured provider). Every interviewer message "
        "is linted against `config/quality.yaml` - word cap, one question "
        "per message, no praise, no answer leaks.",
        "",
        "## Summary",
        "",
        "| Persona | Role / level / difficulty | Messages | Kinds seen | "
        "Violations | Completed | End reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        kinds = ", ".join(
            f"{kind}: {count}" for kind, count in sorted(r.kind_counts.items())
        ) or "-"
        lines.append(
            f"| {r.persona.name} | {r.persona.role} / {r.persona.level} / "
            f"{r.persona.difficulty} | {len(r.messages)} | {kinds} | "
            f"{len(r.violations)} | {'yes' if r.final.get('completed') else 'no'} "
            f"| {r.end_reason or '-'} |"
        )
    lines += [
        "",
        f"**Total messages: {total_messages} - total violations: "
        f"{total_violations}**",
        "",
        "## Violations",
        "",
    ]
    if total_violations:
        for r in results:
            for violation in r.violations:
                lines.append(f"- **{r.persona.name}**: {violation}")
    else:
        lines.append("_None - every message passed the Day 6 rules._")
    lines += ["", "## Persona notes", ""]
    for r in results:
        kinds = ", ".join(
            f"{kind} x{count}" for kind, count in sorted(r.kind_counts.items())
        ) or "no messages"
        lines += [
            f"### {r.persona.name}",
            "",
            f"{r.persona.blurb}",
            "",
            f"- messages: {len(r.messages)} ({kinds})",
            f"- turns: {len(r.final.get('history', []))} - completed: "
            f"{'yes' if r.final.get('completed') else 'no'} - end reason: "
            f"{r.end_reason or '-'}",
            "",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Run every persona, write the report, return the exit code."""
    parser = argparse.ArgumentParser(
        description="Run the six-persona interviewer quality suite."
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="use the configured LLM instead of the deterministic mock",
    )
    parser.add_argument(
        "--report",
        metavar="FILE",
        default=str(REPORT_PATH),
        help="report path (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)  # keep the console report clean

    results = [run_persona(persona, real=args.real) for persona in PERSONAS]
    report = write_report(results, Path(args.report))
    for r in results:
        print(
            f"{r.persona.name}: {len(r.messages)} messages, "
            f"{len(r.violations)} violations, ended: {r.end_reason or '-'}"
        )
    total = sum(len(r.violations) for r in results)
    print(f"Report: {report}")
    print(f"VIOLATIONS: {total}")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
