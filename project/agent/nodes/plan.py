"""Plan node: pick the interview topics for the session.

Day 1: small hard-coded topic list per role. Resume-based planning arrives Day 3.
"""
from __future__ import annotations

from ..state import InterviewState

# Day-1 topic lists; later replaced/extended by resume-based planning.
ROLE_TOPICS: dict[str, list[str]] = {
    "backend": [
        "programming_fundamentals",
        "data_structures",
        "databases_sql",
        "rest_apis",
        "system_design_basics",
    ],
    "frontend": [
        "javascript_basics",
        "dom_events",
        "css_layout",
        "async_javascript",
        "react_basics",
    ],
}

GENERIC_TOPICS: list[str] = [
    "programming_fundamentals",
    "databases_sql",
    "rest_apis",
    "debugging",
    "system_design_basics",
]


def plan(state: InterviewState) -> dict:
    """Pick ordered topics for the role and start the interview on the first one."""
    topics = list(ROLE_TOPICS.get(state.role.strip().lower(), GENERIC_TOPICS))
    return {"plan": topics, "current_topic": topics[0]}
