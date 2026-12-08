"""Tests for the Resume Analyzer agent."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.resume_contract import ResumeAnalysis, ResumeProject
from llm.client import LLMClient, LLMResult, LLMUsage
from resume.analyzer import ResumeAnalyzer, _extract_json


# --- Helpers ---

VALID_ANALYSIS_JSON = json.dumps({
    "skills": ["python", "django", "postgresql", "docker"],
    "projects": [
        {
            "name": "BookSwap",
            "description": "Campus book exchange platform for students.",
            "tech_stack": ["python", "django", "postgresql"],
        },
    ],
    "experience_level": "fresher",
    "probe_topics": ["django orm", "postgresql indexing", "docker networking"],
})


class FakeAnalyzerLLM(LLMClient):
    """Returns a canned JSON response for analyzer tests."""

    def __init__(self, response_text: str = VALID_ANALYSIS_JSON):
        super().__init__(provider="fake", model="fake", api_key="fake")
        self.response_text = response_text
        self.call_count = 0

    def complete(self, prompt: str, variables: dict | None = None) -> LLMResult:
        self.call_count += 1
        return LLMResult(
            text=self.response_text,
            usage=LLMUsage(model="fake", prompt_tokens=200, completion_tokens=100),
        )


SAMPLE_RESUME_TEXT = """
Rahul Sharma
rahul.sharma@email.com | Pune, India

EDUCATION
B.Tech Computer Science — Pune Institute of Technology (2022-2026)

TECHNICAL SKILLS
Languages: Python, Java, JavaScript
Frameworks: Django, Flask, React
Databases: PostgreSQL, MongoDB

PROJECTS
BookSwap - Campus Book Exchange Platform
Built a full-stack web app where students can list, search, and exchange textbooks.
Used Django REST framework for the API and React for the frontend.
Tech: Python, Django, React, PostgreSQL, Docker
"""


# --- _extract_json tests ---


def test_extract_json_plain():
    raw = '{"skills": ["python"]}'
    assert json.loads(_extract_json(raw)) == {"skills": ["python"]}


def test_extract_json_code_fence():
    raw = '```json\n{"skills": ["go"]}\n```'
    assert json.loads(_extract_json(raw)) == {"skills": ["go"]}


def test_extract_json_with_preamble():
    raw = 'Here is my analysis:\n{"skills": ["java"]}'
    assert json.loads(_extract_json(raw)) == {"skills": ["java"]}


# --- ResumeAnalyzer tests ---


def test_analyzer_happy_path():
    """Analyzer returns valid ResumeAnalysis from well-formed LLM JSON."""
    fake_llm = FakeAnalyzerLLM(VALID_ANALYSIS_JSON)
    analyzer = ResumeAnalyzer(llm=fake_llm)
    result = analyzer.analyze(SAMPLE_RESUME_TEXT)

    assert isinstance(result, ResumeAnalysis)
    assert "python" in result.skills
    assert len(result.projects) >= 1
    assert result.projects[0].name == "BookSwap"
    assert result.experience_level == "fresher"
    assert len(result.probe_topics) >= 1
    assert fake_llm.call_count == 1


def test_analyzer_with_code_fence():
    """Analyzer handles LLM output wrapped in code fences."""
    fenced = f"```json\n{VALID_ANALYSIS_JSON}\n```"
    fake_llm = FakeAnalyzerLLM(fenced)
    analyzer = ResumeAnalyzer(llm=fake_llm)
    result = analyzer.analyze(SAMPLE_RESUME_TEXT)
    assert isinstance(result, ResumeAnalysis)


def test_analyzer_retries_on_bad_json():
    """Analyzer retries on invalid JSON and raises after MAX_RETRIES."""
    fake_llm = FakeAnalyzerLLM("this is not json at all")
    analyzer = ResumeAnalyzer(llm=fake_llm)
    with pytest.raises(RuntimeError, match="failed after"):
        analyzer.analyze(SAMPLE_RESUME_TEXT)
    assert fake_llm.call_count == 2  # MAX_RETRIES = 2


def test_analyzer_retries_on_schema_violation():
    """Analyzer retries when JSON is valid but doesn't match ResumeAnalysis."""
    # Missing required field (experience_level not a valid literal)
    bad_schema = json.dumps({
        "skills": ["python"],
        "projects": [],
        "experience_level": "expert",  # not in fresher/junior/mid
        "probe_topics": [],
    })
    fake_llm = FakeAnalyzerLLM(bad_schema)
    analyzer = ResumeAnalyzer(llm=fake_llm)
    with pytest.raises(RuntimeError, match="failed after"):
        analyzer.analyze(SAMPLE_RESUME_TEXT)


def test_analyzer_empty_text_raises():
    """Analyzer raises ValueError on empty resume text."""
    fake_llm = FakeAnalyzerLLM(VALID_ANALYSIS_JSON)
    analyzer = ResumeAnalyzer(llm=fake_llm)
    with pytest.raises(ValueError, match="empty"):
        analyzer.analyze("")
    with pytest.raises(ValueError, match="empty"):
        analyzer.analyze("   ")


def test_analyzer_output_matches_contract():
    """Analyzer output must conform to Dev A's ResumeAnalysis contract.

    Verifies all fields exist and have correct types, including nested
    ResumeProject validation.
    """
    fake_llm = FakeAnalyzerLLM(VALID_ANALYSIS_JSON)
    analyzer = ResumeAnalyzer(llm=fake_llm)
    result = analyzer.analyze(SAMPLE_RESUME_TEXT)

    # Type checks matching the contract.
    assert isinstance(result.skills, list)
    assert all(isinstance(s, str) for s in result.skills)
    assert isinstance(result.projects, list)
    for project in result.projects:
        assert isinstance(project, ResumeProject)
        assert len(project.name) > 0
        assert len(project.description) > 0
        assert isinstance(project.tech_stack, list)
    assert result.experience_level in ("fresher", "junior", "mid")
    assert isinstance(result.probe_topics, list)


def test_retry_sends_repair_prompt():
    """On retry, the prompt includes error context from the previous failure."""

    class CapturingLLM(FakeAnalyzerLLM):
        def __init__(self):
            super().__init__("not json")
            self.prompts: list[str] = []

        def complete(self, prompt, variables=None):
            self.prompts.append(prompt)
            return super().complete(prompt, variables)

    fake_llm = CapturingLLM()
    analyzer = ResumeAnalyzer(llm=fake_llm)
    with pytest.raises(RuntimeError):
        analyzer.analyze(SAMPLE_RESUME_TEXT)
    # First attempt uses base prompt, second has repair suffix.
    assert "RETRY" not in fake_llm.prompts[0]
    assert "RETRY" in fake_llm.prompts[1]


# --- Token logging integration ---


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


def test_analyzer_logs_token_usage():
    """Analyzer calls memory.log_llm_call after a successful LLM call."""
    fake_llm = FakeAnalyzerLLM(VALID_ANALYSIS_JSON)
    fake_mem = FakeMemoryWithLogging()
    analyzer = ResumeAnalyzer(llm=fake_llm, memory=fake_mem, session_id="s1")
    analyzer.analyze(SAMPLE_RESUME_TEXT)

    assert len(fake_mem.calls) == 1
    assert fake_mem.calls[0]["call_type"] == "analyzer"
    assert fake_mem.calls[0]["session_id"] == "s1"


def test_analyzer_no_logging_without_memory():
    """Analyzer works fine without memory/session_id."""
    fake_llm = FakeAnalyzerLLM(VALID_ANALYSIS_JSON)
    analyzer = ResumeAnalyzer(llm=fake_llm)
    result = analyzer.analyze(SAMPLE_RESUME_TEXT)
    assert isinstance(result, ResumeAnalysis)
