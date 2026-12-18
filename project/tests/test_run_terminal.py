"""Terminal runner: answer input, resume flags and the plan/coverage prints."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import run_terminal as rt
from agent.config_loader import load_interview, load_levels
from agent.mock_resume_analyzer import MOCK_ANALYSIS
from agent.planning import build_default_plan
from agent.state import Turn
from llm.client import PROJECT_ROOT

LEVELS = load_levels()


def _input_script(lines: list[str]):
    """Fake builtins.input() that pops scripted lines, then raises EOFError."""
    queue = list(lines)

    def fake_input(prompt: str = "") -> str:
        if not queue:
            raise EOFError
        return queue.pop(0)

    return fake_input


def _no_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    """No paste in progress: an empty line submits."""
    monkeypatch.setattr(rt, "_stdin_has_pending", lambda: False)


def test_single_line_submits_on_empty_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Type a line, press Enter on the empty line: it submits."""
    _no_pending(monkeypatch)
    monkeypatch.setattr("builtins.input", _input_script(["hello", ""]))
    assert rt.read_answer() == "hello"


def test_multi_line_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lines accumulate until the empty line submits them as one answer."""
    _no_pending(monkeypatch)
    monkeypatch.setattr(
        "builtins.input", _input_script(["def f():", "    return 1", ""])
    )
    assert rt.read_answer() == "def f():\n    return 1"


def test_end_marker_submits(monkeypatch: pytest.MonkeyPatch) -> None:
    """/end submits without needing an empty line."""
    monkeypatch.setattr("builtins.input", _input_script(["a", "b", "/end"]))
    assert rt.read_answer() == "a\nb"


def test_end_marker_alone_submits_an_empty_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/end with no text submits '' (bug #2: it does NOT end the session -
    returning None would mean quit, and an end marker would end it here)."""
    _no_pending(monkeypatch)
    monkeypatch.setattr("builtins.input", _input_script(["/end"]))
    assert rt.read_answer() == ""


def test_quit_first_line_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    """'quit' as the first line returns None (runner stops early)."""
    monkeypatch.setattr("builtins.input", _input_script(["quit"]))
    assert rt.read_answer() is None


def test_pasted_block_becomes_one_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A blank line inside a paste does not submit while input is pending -
    this is the bug where pasted code leaked into the next questions."""
    monkeypatch.setattr(
        "builtins.input", _input_script(["code1", "", "code2", ""])
    )
    pending = iter([True, False])  # paste arriving at 1st blank, done at 2nd
    monkeypatch.setattr(rt, "_stdin_has_pending", lambda: next(pending))
    assert rt.read_answer() == "code1\n\ncode2"


def test_eof_submits_partial_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+Z / Ctrl+D (EOF) submits whatever was typed."""
    monkeypatch.setattr("builtins.input", _input_script([]))
    assert rt.read_answer() == ""


def test_empty_submit_gives_empty_string(monkeypatch: pytest.MonkeyPatch) -> None:
    """An immediate empty line is a valid (empty) answer, not a quit."""
    _no_pending(monkeypatch)
    monkeypatch.setattr("builtins.input", _input_script([""]))
    assert rt.read_answer() == ""


# --- Day 3: resume flags and the plan/coverage prints ---------------------

def test_resume_json_loads_a_sample_analysis() -> None:
    """--resume-json reads a data/sample_resumes file into the state."""
    path = PROJECT_ROOT / "data" / "sample_resumes" / "fresher_backend.json"

    inputs = rt.resume_inputs(argparse.Namespace(resume=None, resume_json=str(path)))

    analysis = inputs["resume_analysis"]
    assert analysis.experience_level == "fresher"
    assert len(analysis.projects) == 2
    assert "resume_summary" not in inputs


def test_resume_text_is_passed_to_the_analyzer_node(tmp_path: Path) -> None:
    """--resume keeps the raw text; the graph analyzes it at start."""
    path = tmp_path / "resume.txt"
    path.write_text("B.Tech 2025, Python, SQL, two projects", encoding="utf-8")

    inputs = rt.resume_inputs(argparse.Namespace(resume=str(path), resume_json=None))

    assert inputs == {"resume_summary": "B.Tech 2025, Python, SQL, two projects"}


def test_resume_pdf_fails_loudly_until_dev_b_parser_merges(tmp_path: Path) -> None:
    """PDF input points at --resume-json instead of reading binary garbage."""
    path = tmp_path / "resume.pdf"
    path.write_bytes(b"%PDF-1.4 fake")

    with pytest.raises(SystemExit, match="resume_parser"):
        rt.resume_inputs(argparse.Namespace(resume=str(path), resume_json=None))


def test_invalid_resume_json_exits_with_a_clear_error(tmp_path: Path) -> None:
    """A JSON that is not a ResumeAnalysis stops before the interview starts."""
    path = tmp_path / "broken.json"
    path.write_text('{"skills": "not a list"}', encoding="utf-8")

    with pytest.raises(SystemExit, match="ResumeAnalysis"):
        rt.resume_inputs(argparse.Namespace(resume=None, resume_json=str(path)))


def test_missing_resume_file_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not found"):
        rt.resume_inputs(
            argparse.Namespace(resume=str(tmp_path / "nope.txt"), resume_json=None)
        )


def test_no_resume_flag_adds_nothing() -> None:
    assert rt.resume_inputs(argparse.Namespace(resume=None, resume_json=None)) == {}


def test_verbose_plan_prints_every_item_and_the_rationale(capsys) -> None:
    """--verbose shows the plan before the interview, including project refs."""
    plan = build_default_plan(
        role="backend",
        level="fresher",
        difficulty="medium",
        core_topics=list(LEVELS.topics["backend"]),
        resume=MOCK_ANALYSIS,
        total_questions=5,
        followup_cap=1,
    )

    rt._print_plan({"interview_plan": plan})

    out = capsys.readouterr().out
    assert "[warmup] programming_fundamentals @ easy" in out
    assert "Expense Tracker API" in out
    assert f"rationale: {plan.rationale}" in out


def test_plan_coverage_reports_asked_and_missing_items(capsys) -> None:
    """The end summary says which plan items were asked and which projects came up."""
    plan = build_default_plan(
        role="backend",
        level="fresher",
        difficulty="medium",
        core_topics=list(LEVELS.topics["backend"]),
        resume=MOCK_ANALYSIS,
        total_questions=5,
        followup_cap=1,
    )
    asked_topic = plan.items[1].topic  # the first project item
    state = {
        "interview_plan": plan,
        "resume_analysis": MOCK_ANALYSIS,
        "history": [
            Turn(
                question=f"Tell me about {asked_topic}",
                answer="I built it with FastAPI",
                topic=asked_topic,
            )
        ],
    }

    rt._print_plan_coverage(state)

    out = capsys.readouterr().out
    assert "NOT asked" in out
    assert f"{asked_topic} @ medium: asked 1x" in out
    assert f"Resume projects discussed: {asked_topic}" in out


# --- Day 6 bug #1: input lost at the menu ----------------------------------


def test_ctrl_d_at_menu_exits_with_one_friendly_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """EOFError at the menu -> SystemExit with the config line, no traceback."""

    def _eof(prompt: str = "") -> str:
        raise EOFError("EOF when reading a line")

    monkeypatch.setattr("builtins.input", _eof)

    with pytest.raises(SystemExit) as excinfo:
        rt.main([])

    out = capsys.readouterr().out
    assert excinfo.value.code == 1
    line = load_interview().end.menu_abort_line
    assert out.count(line) == 1
    assert "Traceback" not in out
    assert "EOFError" not in out


def test_ctrl_c_at_menu_exits_the_same_way(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """KeyboardInterrupt (Ctrl+C) at the menu exits exactly like EOF."""

    def _ctrl_c(prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", _ctrl_c)

    with pytest.raises(SystemExit) as excinfo:
        rt.main([])

    out = capsys.readouterr().out
    assert excinfo.value.code == 1
    assert out.count(load_interview().end.menu_abort_line) == 1
    assert "Traceback" not in out
