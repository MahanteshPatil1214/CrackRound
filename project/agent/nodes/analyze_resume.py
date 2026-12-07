"""analyze_resume node: turn resume text into a ResumeAnalysis (Day 3).

The router only visits this node when the session actually carries a resume
(text or an already-parsed analysis). The analyzer itself is chosen by
RESUME_ANALYZER in .env ('mock' or 'real'), so plugging in Dev B's real
analyzer needs no graph change.
"""
from __future__ import annotations

import logging
from typing import Callable

from ..resume_contract import ResumeAnalysis
from ..state import InterviewState

logger = logging.getLogger("agent.nodes.analyze_resume")


def make_analyze_resume_node(
    analyzer: Callable[[str], ResumeAnalysis],
) -> Callable[[InterviewState], dict]:
    """Build the node around one ``(resume text) -> ResumeAnalysis`` callable."""

    def analyze_resume(state: InterviewState) -> dict:
        """Analyze the resume text once; keep an analysis supplied up front."""
        if state.resume_analysis is not None:
            return {}  # already parsed (--resume-json) - nothing to do
        text = (state.resume_summary or "").strip()
        if not text:
            return {}
        try:
            analysis = ResumeAnalysis.model_validate(analyzer(text))
        except Exception as exc:  # noqa: BLE001 - a bad resume must fail loudly
            raise RuntimeError(f"Resume analyzer failed: {exc}") from exc
        logger.info(
            "Resume analyzed: %d skills, %d projects, level=%s",
            len(analysis.skills),
            len(analysis.projects),
            analysis.experience_level,
        )
        return {"resume_analysis": analysis}

    return analyze_resume
