"""Interview state models for the LangGraph interview loop."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .contracts import EvaluatorOutput
from .difficulty import DifficultyChange
from .planning import InterviewPlan
from .resume_contract import ResumeAnalysis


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
    # Day 2: question provenance ("" for follow-ups, "generated" when the bank
    # had no match). Lets us exclude already-asked questions and analyse the bank.
    question_id: str = Field(
        default="", description="Bank question id, 'generated', or '' for follow-ups"
    )
    expected_points: list[str] = Field(
        default_factory=list,
        description="Grading points a good answer covers (bank questions only)",
    )
    # Day 6: input-guard verdict for this answer ("" before the guard ran).
    # An unevaluated turn with a handled class was redirected or skipped;
    # the summary and the quality report use it to explain a missing score.
    input_class: str = Field(
        default="",
        description="valid | empty | too_short | gibberish | very_long | "
        "echoes_question | copy_paste | off_topic",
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
    # Day 3: the structured plan and the resume facts behind it. Both are
    # optional so Day-1/2 states (and tests) keep working unchanged.
    interview_plan: InterviewPlan | None = Field(
        default=None, description="Full plan with kinds, difficulties and rationale"
    )
    resume_analysis: ResumeAnalysis | None = Field(
        default=None, description="Facts extracted from the candidate's resume"
    )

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
    # Day 2: provenance of the pending question; wait_for_answer copies these
    # onto the Turn it appends to history.
    current_question_id: str = Field(
        default="", description="Bank id / 'generated' for the pending question"
    )
    current_expected_points: list[str] = Field(
        default_factory=list, description="Expected points for the pending question"
    )

    # --- difficulty adaptation (Day 4) ---
    # Live difficulty the ask node uses; empty until the controller changes it,
    # so the plan's target_difficulty drives the ramp until the first change.
    current_difficulty: str = Field(
        default="", description="Controller's live difficulty ('' = follow the plan)"
    )
    difficulty_history: list[DifficultyChange] = Field(
        default_factory=list, description="Applied difficulty changes, in order"
    )
    turns_since_change: int = Field(
        default=0, description="Turns since the last difficulty change (0 = just changed)"
    )
    adapt_decision: str = Field(
        default="", description="Last controller verdict, one line (--verbose)"
    )

    # --- hints (Day 4) ---
    hint_flag: bool = Field(
        default=False,
        description="Set by adapt: the candidate is struggling on this answer",
    )
    pending_hint: str = Field(
        default="", description="Hint to show with the next interrupt (cleared on answer)"
    )
    hints_used: int = Field(
        default=0, description="Hints given for the CURRENT question (reset by ask)"
    )
    hints_total: int = Field(default=0, description="Hints given in this session")
    neutral_line: str = Field(
        default="", description="One neutral line when a hinted retry still fails"
    )

    # --- cross-session memory (Day 4) ---
    carried_weak_topics: list[str] = Field(
        default_factory=list,
        description="Weak topics pulled into this plan from earlier sessions",
    )

    # --- input guard (Day 6) ---
    # Verdict of the guard node for the answer just given; the empty string
    # means no guard run yet (or nothing to classify). Step 6 routes on it.
    input_class: str = Field(
        default="",
        description="valid | empty | too_short | gibberish | very_long | "
        "echoes_question | copy_paste | off_topic",
    )
    # Step 6: one redirect per question at most. pending_redirect rides the
    # next interrupt (like pending_hint) and is cleared when the candidate
    # answers again; redirects_used resets on every new question (ask node).
    pending_redirect: str = Field(
        default="",
        description="Unusable-answer line shown before the same question is asked again",
    )
    redirects_used: int = Field(
        default=0, ge=0, description="Redirects already shown for this question"
    )

    # --- internal control flow ---
    decision: Literal["start", "follow_up", "next_topic", "end"] = Field(
        default="start", description="What the decide node chose after the last answer"
    )
    next_action: Literal["ask", "end"] = Field(
        default="ask", description="Router target after the decide node"
    )
    decision_reason: str = Field(
        default="", description="Why decide chose this action (shown by --verbose)"
    )
    end_requested: bool = Field(
        default=False,
        description="Candidate typed 'end'; decide ends without scoring that turn",
    )
    # Day 6: wall-clock start of the session (epoch seconds), stamped by the
    # plan node; decide ends the interview once end.max_minutes has passed.
    # 0 means "never stamped" (states built without the plan node), which
    # skips the time check.
    started_at: float = Field(
        default=0.0,
        ge=0,
        description="Epoch seconds when the session started (0 = no limit known)",
    )
    is_follow_up: bool = Field(
        default=False, description="Whether current_question is a follow-up question"
    )
    completed: bool = Field(default=False, description="Set True by the end node")
