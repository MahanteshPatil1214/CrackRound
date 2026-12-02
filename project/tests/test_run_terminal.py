"""Terminal answer input: multi-line answers, paste draining, quit."""
from __future__ import annotations

import pytest

import run_terminal as rt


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
