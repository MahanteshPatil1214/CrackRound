"""Resume analyzer selection: mock (no dependency on Dev B) or real (Day 3).

``analyze_resume(text)`` returns a ResumeAnalysis. The implementation is
picked from RESUME_ANALYZER in .env ('mock' or 'real') exactly like
EVALUATOR, so the graph never changes:

- mock: deterministic stand-in with a fresher backend candidate (two
  projects) so planning/questions are testable before Dev B merges.
- real: Dev B's analyzer in tools/resume_analyzer.py (analyze_resume API).
"""
from __future__ import annotations

import logging
import os

from .resume_contract import ResumeAnalysis, ResumeProject

logger = logging.getLogger("agent.mock_resume_analyzer")

# Deterministic mock: a fresher backend candidate with two projects.
MOCK_ANALYSIS = ResumeAnalysis(
    skills=["Python", "SQL", "REST APIs", "Git"],
    projects=[
        ResumeProject(
            name="Expense Tracker API",
            description=(
                "A REST API for tracking personal expenses with categories, "
                "monthly reports and CSV export; built as a college major project."
            ),
            tech_stack=["Python", "FastAPI", "PostgreSQL", "Docker"],
        ),
        ResumeProject(
            name="Campus Event Portal",
            description=(
                "A web portal where students register for college events; "
                "includes email confirmations and an admin dashboard."
            ),
            tech_stack=["Python", "Flask", "SQLite", "Jinja2"],
        ),
    ],
    experience_level="fresher",
    probe_topics=["indexes and query tuning", "JWT authentication", "docker networking"],
)


def _mock_analyze(text: str) -> ResumeAnalysis:
    """Return the fixed mock analysis (text is accepted but not parsed)."""
    return MOCK_ANALYSIS.model_copy(deep=True)


def load_resume_analyzer(name: str | None = None):
    """Pick the analyzer from RESUME_ANALYZER env ('mock' or 'real').

    Returns a callable ``(text) -> ResumeAnalysis``.
    """
    chosen = (name or os.getenv("RESUME_ANALYZER", "mock")).lower()
    if chosen == "mock":
        return _mock_analyze
    if chosen == "real":
        try:
            from tools.resume_analyzer import analyze_resume  # Dev B's file
        except ImportError as exc:
            raise RuntimeError(
                "RESUME_ANALYZER=real but tools/resume_analyzer.py does not exist yet "
                "(Dev B's analyzer not merged). Use RESUME_ANALYZER=mock."
            ) from exc
        return analyze_resume
    raise ValueError(f"Unknown RESUME_ANALYZER {chosen!r} (use 'mock' or 'real')")
