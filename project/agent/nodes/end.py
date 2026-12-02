"""End node: mark the interview session complete."""
from __future__ import annotations

from ..state import InterviewState


def end(state: InterviewState) -> dict:
    """Terminal node; the runner prints the summary from the final state."""
    return {"completed": True}
