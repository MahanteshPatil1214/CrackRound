"""Interview state models for the LangGraph interview loop."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .contracts import EvaluatorOutput


class Turn(BaseModel):
    """One question/answer exchange in the interview."""

    question: str = Field(description="The question that was asked")
    answer: str = Field(description="The candidate's answer")
    topic: str = Field(description="Planned topic this turn belongs to")
    evaluation: EvaluatorOutput | None = Field(
        default=None, description="Filled in by the evaluate node"
    )
    is_follow_up: bool = Field(
        default=False, description="Whether this turn's question was a follow-up"
    )


class InterviewState(BaseModel):
    """Full state of one interview session; this is the LangGraph state schema.

    Fields mirror the Day-1 contract. The ``decision``/``next_action``/
    ``is_follow_up``/``completed`` fields are internal control-flow values
    produced by the decide node and read by the router and ask node.
    """

    # --- session inputs ---
    role: str = Field(description="backend / frontend ...")
    level: str = Field(description="fresher / junior / mid")
    difficulty: str = Field(description="easy / medium / hard")
    resume_summary: str | None = Field(
        default=None, description="Optional; resume-based planning arrives Day 3"
    )
    user_id: str = Field(default="test_user", description="Every run carries a user id")
    session_id: str = Field(default="test_session", description="Every run carries a session id")

    # --- plan ---
    plan: list[str] = Field(default_factory=list, description="Planned topics in order")

    # --- conversation memory (in-session) ---
    history: list[Turn] = Field(default_factory=list, description="All turns so far")
    scores: dict[str, float] = Field(
        default_factory=dict, description="topic -> running average score (1.0..5.0)"
    )
    weak_topics: list[str] = Field(
        default_factory=list, description="Topics whose average score is below pass_score"
    )
    current_question: str = Field(default="", description="Question waiting for an answer")
    current_topic: str = Field(default="", description="Topic of the current question")
    turn_count: int = Field(default=0, description="Number of questions asked so far")

    # --- internal control flow ---
    decision: Literal["start", "follow_up", "next_topic", "end"] = Field(
        default="start", description="What the decide node chose after the last answer"
    )
    next_action: Literal["ask", "end"] = Field(
        default="ask", description="Router target after the decide node"
    )
    is_follow_up: bool = Field(
        default=False, description="Whether current_question is a follow-up question"
    )
    completed: bool = Field(default=False, description="Set True by the end node")
