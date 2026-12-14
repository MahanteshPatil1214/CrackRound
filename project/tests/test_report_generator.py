"""Tests for the Report Generator agent and renderers."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from llm.client import LLMClient, LLMResult, LLMUsage
from report.generator import (
    InterviewReport,
    QuestionReport,
    ReportGenerator,
    ReportSummary,
    TopicRecommendation,
    ProgressReport,
    _extract_json,
    _format_session_data,
    _format_previous_session,
)
from report.renderer import (
    render_terminal,
    render_markdown,
    render_html,
    save_markdown,
    save_html,
)


# --- Valid report JSON for the fake LLM ---

VALID_REPORT_JSON = json.dumps({
    "per_question": [
        {
            "question": "What is a hash map?",
            "topic": "data_structures",
            "candidate_answer_excerpt": "A hash map stores key-value pairs using a hash function",
            "scores": {"correctness": 4, "depth": 4, "examples": 3, "clarity": 4},
            "average_score": 3.75,
            "feedback": "Good explanation with solid understanding of the basics.",
            "model_answer_excerpt": "A hash map uses a hash function to map keys to array indices for O(1) average lookups.",
            "verdict": "adequate",
        },
        {
            "question": "Explain database indexing.",
            "topic": "databases_sql",
            "candidate_answer_excerpt": "An index is like a B-tree that makes queries faster",
            "scores": {"correctness": 5, "depth": 4, "examples": 4, "clarity": 5},
            "average_score": 4.5,
            "feedback": "Excellent explanation with real numbers and trade-off awareness.",
            "model_answer_excerpt": "A database index is a B-tree structure that enables O(log n) lookups instead of O(n) scans.",
            "verdict": "strong",
        },
    ],
    "summary": {
        "overall_average": 4.1,
        "strengths": [
            "Strong grasp of database internals with concrete examples",
            "Clear, structured explanations that build from basics to trade-offs",
        ],
        "gaps": [
            "Hash map explanation could include more real-world use cases",
            "Could demonstrate deeper understanding of collision resolution strategies",
        ],
        "top_3_topics_to_practice": [
            {"topic": "data_structures", "reason": "Needs more depth on internal mechanics and trade-offs"},
            {"topic": "system_design", "reason": "Not covered in this session — important for backend roles"},
            {"topic": "concurrency", "reason": "Related to database performance, would strengthen overall understanding"},
        ],
    },
    "progress": None,
})

VALID_REPORT_WITH_PROGRESS = json.dumps({
    "per_question": [
        {
            "question": "What is a hash map?",
            "topic": "data_structures",
            "candidate_answer_excerpt": "Uses hash functions for O(1) lookups",
            "scores": {"correctness": 4, "depth": 3, "examples": 3, "clarity": 4},
            "average_score": 3.5,
            "feedback": "Decent but could go deeper.",
            "model_answer_excerpt": "Hash maps provide O(1) average-case lookups.",
            "verdict": "adequate",
        },
    ],
    "summary": {
        "overall_average": 3.5,
        "strengths": ["Improving clarity"],
        "gaps": ["Needs more depth"],
        "top_3_topics_to_practice": [
            {"topic": "data_structures", "reason": "Core weakness"},
        ],
    },
    "progress": {
        "improved_areas": ["clarity", "structure"],
        "declined_areas": ["depth"],
        "overall_trend": "improving",
        "trend_explanation": "Better structure but depth regressed slightly.",
        "session_count": 3,
    },
})


# --- Fake LLM ---

class FakeReportLLM(LLMClient):
    """Returns a canned JSON response for report tests."""

    def __init__(self, response_text: str = VALID_REPORT_JSON):
        super().__init__(provider="fake", model="fake", api_key="fake")
        self.response_text = response_text
        self.call_count = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str, variables: dict | None = None) -> LLMResult:
        self.call_count += 1
        self.prompts.append(prompt)
        return LLMResult(
            text=self.response_text,
            usage=LLMUsage(model="fake", prompt_tokens=500, completion_tokens=300),
        )


# --- Sample session history ---

SAMPLE_HISTORY = [
    {
        "question": "What is a hash map?",
        "answer": "A hash map stores key-value pairs using a hash function for O(1) lookups.",
        "topic": "data_structures",
        "score": 3.75,
        "scores_json": json.dumps({"correctness": 4, "depth": 4, "examples": 3, "clarity": 4}),
        "feedback": "Good explanation.",
        "model_answer": "A hash map uses a hash function to map keys to array indices.",
        "created_at": "2026-12-11 10:00:00",
    },
    {
        "question": "Explain database indexing.",
        "answer": "An index is a B-tree that makes queries O(log n) instead of O(n).",
        "topic": "databases_sql",
        "score": 4.5,
        "scores_json": json.dumps({"correctness": 5, "depth": 4, "examples": 4, "clarity": 5}),
        "feedback": "Excellent explanation.",
        "model_answer": "A database index is a B-tree structure for fast lookups.",
        "created_at": "2026-12-11 10:05:00",
    },
]


# ---------------------------------------------------------------------------
# _extract_json tests
# ---------------------------------------------------------------------------


def test_extract_json_plain():
    raw = '{"per_question": []}'
    assert json.loads(_extract_json(raw)) == {"per_question": []}


def test_extract_json_code_fence():
    raw = '```json\n{"per_question": []}\n```'
    assert json.loads(_extract_json(raw)) == {"per_question": []}


def test_extract_json_with_preamble():
    raw = 'Here is the report:\n{"per_question": []}'
    assert json.loads(_extract_json(raw)) == {"per_question": []}


# ---------------------------------------------------------------------------
# _format helpers tests
# ---------------------------------------------------------------------------


def test_format_session_data_includes_questions():
    result = _format_session_data(SAMPLE_HISTORY)
    assert "What is a hash map?" in result
    assert "database indexing" in result
    assert "data_structures" in result


def test_format_session_data_with_meta():
    meta = {"role": "backend", "level": "fresher", "difficulty": "medium", "session_id": "s1"}
    result = _format_session_data(SAMPLE_HISTORY, meta)
    assert "Role: backend" in result
    assert "Level: fresher" in result


def test_format_previous_session_empty():
    assert "(No previous session)" in _format_previous_session(None)
    assert "(No previous session)" in _format_previous_session([])


def test_format_previous_session_with_data():
    result = _format_previous_session(SAMPLE_HISTORY)
    assert "data_structures" in result
    assert "databases_sql" in result


# ---------------------------------------------------------------------------
# ReportGenerator tests
# ---------------------------------------------------------------------------


def test_generator_happy_path():
    """Generator returns valid InterviewReport from well-formed LLM JSON."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    gen = ReportGenerator(llm=fake_llm)
    report = gen.generate(SAMPLE_HISTORY)

    assert isinstance(report, InterviewReport)
    assert len(report.per_question) == 2
    assert report.per_question[0].topic == "data_structures"
    assert report.per_question[1].verdict == "strong"
    assert report.summary.overall_average == 4.1
    assert len(report.summary.strengths) == 2
    assert len(report.summary.gaps) == 2
    assert len(report.summary.top_3_topics_to_practice) == 3
    assert report.progress is None
    assert fake_llm.call_count == 1


def test_generator_with_progress():
    """Generator handles progress data from previous session."""
    fake_llm = FakeReportLLM(VALID_REPORT_WITH_PROGRESS)
    gen = ReportGenerator(llm=fake_llm)
    report = gen.generate(
        SAMPLE_HISTORY,
        previous_history=SAMPLE_HISTORY,
    )

    assert report.progress is not None
    assert report.progress.overall_trend == "improving"
    assert report.progress.session_count == 3
    assert "clarity" in report.progress.improved_areas


def test_generator_with_code_fence():
    """Generator handles LLM output wrapped in code fences."""
    fenced = f"```json\n{VALID_REPORT_JSON}\n```"
    fake_llm = FakeReportLLM(fenced)
    gen = ReportGenerator(llm=fake_llm)
    report = gen.generate(SAMPLE_HISTORY)
    assert isinstance(report, InterviewReport)


def test_generator_retries_on_bad_json():
    """Generator retries on invalid JSON and raises after MAX_RETRIES."""
    fake_llm = FakeReportLLM("this is not json")
    gen = ReportGenerator(llm=fake_llm)
    with pytest.raises(RuntimeError, match="failed after"):
        gen.generate(SAMPLE_HISTORY)
    assert fake_llm.call_count == 2


def test_generator_empty_history_raises():
    """Generator raises ValueError on empty session history."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    gen = ReportGenerator(llm=fake_llm)
    with pytest.raises(ValueError, match="empty session"):
        gen.generate([])


def test_retry_sends_repair_prompt():
    """On retry, the prompt includes error context from the previous failure."""
    fake_llm = FakeReportLLM("not json at all")
    gen = ReportGenerator(llm=fake_llm)
    with pytest.raises(RuntimeError):
        gen.generate(SAMPLE_HISTORY)
    assert "RETRY" not in fake_llm.prompts[0]
    assert "RETRY" in fake_llm.prompts[1]


def test_session_data_included_in_prompt():
    """The prompt sent to the LLM includes the session data."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    gen = ReportGenerator(llm=fake_llm)
    gen.generate(SAMPLE_HISTORY)
    prompt = fake_llm.prompts[0]
    assert "What is a hash map?" in prompt
    assert "database indexing" in prompt


def test_previous_session_included_in_prompt():
    """The prompt includes previous session summary when provided."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    gen = ReportGenerator(llm=fake_llm)
    gen.generate(SAMPLE_HISTORY, previous_history=SAMPLE_HISTORY)
    prompt = fake_llm.prompts[0]
    assert "data_structures" in prompt
    assert "Previous session overall average" in prompt


# ---------------------------------------------------------------------------
# Token logging tests
# ---------------------------------------------------------------------------


class FakeMemoryWithLogging:
    """Minimal stand-in for SQLiteMemory."""

    def __init__(self):
        self.calls: list[dict] = []

    def log_llm_call(self, session_id, call_type, model, prompt_tokens, completion_tokens, cost=0.0):
        self.calls.append({
            "session_id": session_id,
            "call_type": call_type,
            "model": model,
        })


def test_generator_logs_token_usage():
    """Generator calls memory.log_llm_call after a successful LLM call."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    fake_mem = FakeMemoryWithLogging()
    gen = ReportGenerator(llm=fake_llm, memory=fake_mem)
    gen.generate(SAMPLE_HISTORY)

    assert len(fake_mem.calls) == 1
    assert fake_mem.calls[0]["call_type"] == "report"


def test_generator_works_without_memory():
    """Generator works fine without memory."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    gen = ReportGenerator(llm=fake_llm)
    report = gen.generate(SAMPLE_HISTORY)
    assert isinstance(report, InterviewReport)


# ---------------------------------------------------------------------------
# generate_from_memory tests
# ---------------------------------------------------------------------------


class FakeMemoryStore:
    """Fake memory store for generate_from_memory tests."""

    def __init__(self, history: list[dict], sessions: list[dict] | None = None):
        self._history = history
        self._sessions = sessions or []

    def get_history(self, user_id: str, session_id: str) -> list[dict]:
        return self._history

    def get_user_sessions(self, user_id: str) -> list[dict]:
        return self._sessions


def test_generate_from_memory_no_previous():
    """generate_from_memory works when there is no previous session."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    store = FakeMemoryStore(
        history=SAMPLE_HISTORY,
        sessions=[{"session_id": "s1", "role": "backend"}],
    )
    gen = ReportGenerator(llm=fake_llm, memory=store)
    report = gen.generate_from_memory("user1", "s1")
    assert isinstance(report, InterviewReport)


def test_generate_from_memory_with_previous():
    """generate_from_memory pulls previous session for progress."""
    fake_llm = FakeReportLLM(VALID_REPORT_WITH_PROGRESS)
    store = FakeMemoryStore(
        history=SAMPLE_HISTORY,
        sessions=[
            {"session_id": "s2", "role": "backend"},
            {"session_id": "s1", "role": "backend"},
        ],
    )
    gen = ReportGenerator(llm=fake_llm, memory=store)
    report = gen.generate_from_memory("user1", "s2")
    assert isinstance(report, InterviewReport)


def test_generate_from_memory_requires_memory():
    """generate_from_memory raises without a memory store."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    gen = ReportGenerator(llm=fake_llm)
    with pytest.raises(RuntimeError, match="Memory store is required"):
        gen.generate_from_memory("user1", "s1")


def test_generate_from_memory_empty_history_raises():
    """generate_from_memory raises for session with no answers."""
    fake_llm = FakeReportLLM(VALID_REPORT_JSON)
    store = FakeMemoryStore(history=[], sessions=[])
    gen = ReportGenerator(llm=fake_llm, memory=store)
    with pytest.raises(ValueError, match="No answers found"):
        gen.generate_from_memory("user1", "s1")


# ---------------------------------------------------------------------------
# Renderer tests
# ---------------------------------------------------------------------------


def _make_report() -> InterviewReport:
    """Build a report object for renderer tests."""
    return InterviewReport(**json.loads(VALID_REPORT_JSON))


def _make_report_with_progress() -> InterviewReport:
    """Build a report with progress data."""
    return InterviewReport(**json.loads(VALID_REPORT_WITH_PROGRESS))


class TestTerminalRenderer:
    """Test terminal output."""

    def test_renders_without_error(self):
        buf = io.StringIO()
        render_terminal(_make_report(), out=buf)
        output = buf.getvalue()
        assert "INTERVIEW REPORT" in output

    def test_includes_per_question(self):
        buf = io.StringIO()
        render_terminal(_make_report(), out=buf)
        output = buf.getvalue()
        assert "data_structures" in output
        assert "databases_sql" in output
        assert "[STRONG]" in output

    def test_includes_summary(self):
        buf = io.StringIO()
        render_terminal(_make_report(), out=buf)
        output = buf.getvalue()
        assert "4.1" in output
        assert "Strengths" in output
        assert "Next things to learn" in output

    def test_includes_progress(self):
        buf = io.StringIO()
        render_terminal(_make_report_with_progress(), out=buf)
        output = buf.getvalue()
        assert "Progress" in output
        assert "improving" in output
        assert "Sessions completed: 3" in output


class TestMarkdownRenderer:
    """Test markdown output."""

    def test_renders_valid_markdown(self):
        md = render_markdown(_make_report())
        assert "# Interview Report" in md
        assert "## Per-Question Feedback" in md
        assert "## Overall Summary" in md

    def test_includes_scores(self):
        md = render_markdown(_make_report())
        assert "3.75" in md or "3.8" in md
        assert "4.5" in md

    def test_progress_section(self):
        md = render_markdown(_make_report_with_progress())
        assert "## Progress vs Previous Session" in md
        assert "improving" in md


class TestHTMLRenderer:
    """Test HTML output."""

    def test_renders_valid_html(self):
        html = render_html(_make_report())
        assert "<!DOCTYPE html>" in html
        assert "CrackRound Interview Report" in html

    def test_includes_question_cards(self):
        html = render_html(_make_report())
        assert 'class="question-card"' in html
        assert "data_structures" in html

    def test_includes_verdict_badges(self):
        html = render_html(_make_report())
        assert "verdict-strong" in html
        assert "verdict-adequate" in html

    def test_escapes_html(self):
        """HTML content in answers is escaped."""
        report = _make_report()
        report.per_question[0].candidate_answer_excerpt = '<script>alert("xss")</script>'
        html = render_html(report)
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_progress_card(self):
        html = render_html(_make_report_with_progress())
        assert 'class="progress-card"' in html
        assert "improving" in html


class TestFileSavers:
    """Test file save functions."""

    def test_save_markdown(self, tmp_path):
        path = tmp_path / "report.md"
        result = save_markdown(_make_report(), path)
        assert result == path
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "# Interview Report" in content

    def test_save_html(self, tmp_path):
        path = tmp_path / "report.html"
        result = save_html(_make_report(), path)
        assert result == path
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content

    def test_save_creates_dirs(self, tmp_path):
        path = tmp_path / "sub" / "dir" / "report.md"
        save_markdown(_make_report(), path)
        assert path.exists()
