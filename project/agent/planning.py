"""Interview plan models and validation rules (Day 3).

The planner LLM returns a plan; the rules here are enforced in code AFTER
the response (never trusted to the prompt alone): warm-up first, real
resume projects only, no duplicate topics, exact length, gradual ramp.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from llm.client import load_prompt, render_prompt

from .resume_contract import ResumeAnalysis

PlanKind = Literal["warmup", "resume_project", "skill_topic", "core_topic"]
PlanSource = Literal["resume", "default"]

# easy < medium < hard: the order the difficulty ramp must respect.
_RANK = {"easy": 0, "medium": 1, "hard": 2}
_NAME = {rank: name for name, rank in _RANK.items()}


class PlanItem(BaseModel):
    """One planned question slot, in interview order."""

    topic: str = Field(min_length=1, description="Topic slug, skill, or project name")
    kind: PlanKind = Field(description="warmup / resume_project / skill_topic / core_topic")
    source: PlanSource = Field(description="resume (from the analysis) or default")
    target_difficulty: Literal["easy", "medium", "hard"] = Field(
        description="Difficulty this item should be asked at"
    )
    max_followups: int = Field(ge=0, description="Follow-up cap for this item")
    project_ref: str | None = Field(
        default=None, description="Exact project name from ResumeAnalysis (resume_project only)"
    )


class InterviewPlan(BaseModel):
    """Ordered plan for one interview, plus why it was chosen."""

    items: list[PlanItem] = Field(min_length=1)
    total_questions: int = Field(ge=1, description="Planned length (== max_main_questions)")
    rationale: str = Field(min_length=1, description="Short 'why these topics' for --verbose")

    @model_validator(mode="after")
    def _project_ref_rules(self) -> "InterviewPlan":
        """resume_project items must name a project; other kinds must not."""
        for item in self.items:
            if item.kind == "resume_project" and not item.project_ref:
                raise ValueError(f"resume_project item '{item.topic}' needs a project_ref")
            if item.kind != "resume_project" and item.project_ref is not None:
                raise ValueError(f"item '{item.topic}' is not a resume_project; no project_ref")
        return self

    def topics(self) -> list[str]:
        """Topic strings in order (mirrors the legacy state.plan field)."""
        return [item.topic for item in self.items]

    def item_for(self, topic: str) -> PlanItem | None:
        """The plan item for a topic, or None (e.g. follow-up turns)."""
        for item in self.items:
            if item.topic == topic:
                return item
        return None


def validate_plan(
    plan: InterviewPlan,
    *,
    resume: ResumeAnalysis | None,
    role: str,
    difficulty: str,
    known_topics: set[str],
    expected_total: int,
    followup_cap: int,
) -> list[str]:
    """Return every rule violation; an empty list means the plan is valid.

    ``known_topics`` are the core topic slugs the role can actually be asked
    from (levels.yaml), so the plan never targets a topic neither the bank
    nor the prompt scope can support. ``expected_total`` is the configured
    question count and ``followup_cap`` the configured per-topic hard cap.
    """
    errors: list[str] = []

    if plan.total_questions != expected_total:
        errors.append(
            f"total_questions {plan.total_questions} != configured {expected_total}"
        )
    if len(plan.items) != plan.total_questions:
        errors.append(
            f"length {len(plan.items)} != total_questions {plan.total_questions}"
        )

    first = plan.items[0]
    if first.kind != "warmup":
        errors.append(f"first item must be a warm-up, got '{first.kind}'")
    if first.target_difficulty != "easy":
        errors.append("warm-up must be target_difficulty=easy")

    # Difficulty ramp: never down, never past the chosen difficulty, and the
    # last item must actually reach it (the interview ends at real depth).
    session_rank = _RANK.get(difficulty)
    previous_rank = -1
    previous_name = ""
    for item in plan.items:
        rank = _RANK[item.target_difficulty]
        if rank < previous_rank:
            errors.append(
                f"difficulty ramps down at '{item.topic}' "
                f"({item.target_difficulty} after {previous_name})"
            )
        previous_rank, previous_name = rank, item.target_difficulty
        if session_rank is not None and rank > session_rank:
            errors.append(
                f"'{item.topic}' targets {item.target_difficulty}, above the "
                f"chosen difficulty {difficulty}"
            )
    if session_rank is not None and _RANK[plan.items[-1].target_difficulty] != session_rank:
        errors.append(
            f"plan must end at difficulty '{difficulty}', got "
            f"{plan.items[-1].target_difficulty}"
        )

    for item in plan.items:
        if item.max_followups > followup_cap:
            errors.append(
                f"'{item.topic}' allows {item.max_followups} follow-ups, "
                f"above the cap {followup_cap}"
            )

    seen: set[str] = set()
    for item in plan.items:
        key = item.topic.strip().lower()
        if key in seen:
            errors.append(f"duplicate topic '{item.topic}'")
        seen.add(key)

    core = {t.strip().lower() for t in known_topics}
    if resume:
        resume_topics = {
            t.strip().lower()
            for t in [*resume.skills, *resume.probe_topics]
        }
        project_names = {p.name.strip().lower() for p in resume.projects}
    else:
        resume_topics, project_names = set(), set()

    resume_project_items = [i for i in plan.items if i.kind == "resume_project"]
    if resume is not None and resume.projects and not resume_project_items:
        errors.append("resume projects given but no resume_project item planned")
    if resume is None and resume_project_items:
        errors.append("resume_project item planned without a resume")

    for item in plan.items:
        topic = item.topic.strip().lower()
        if item.kind == "resume_project":
            if item.project_ref and item.project_ref.strip().lower() not in project_names:
                errors.append(f"invented project '{item.project_ref}' (not in the resume)")
            if item.source != "resume":
                errors.append(f"resume_project '{item.topic}' must have source=resume")
        elif item.kind == "skill_topic":
            if resume is None:
                errors.append(f"skill_topic '{item.topic}' planned without a resume")
            elif topic not in resume_topics:
                errors.append(f"skill topic '{item.topic}' not in resume skills/probe_topics")
        elif item.kind == "core_topic":
            if topic not in core:
                errors.append(f"core topic '{item.topic}' not a known {role} topic")
        elif item.kind == "warmup":
            # Warm-up may be a listed skill or a simple core fundamentals topic.
            if topic not in resume_topics and topic not in core:
                errors.append(f"warm-up topic '{item.topic}' unknown (not a skill or core topic)")
        if resume is None and item.source != "default":
            errors.append(f"'{item.topic}' has source=resume but no resume given")

    return errors


def build_default_plan(
    *,
    role: str,
    level: str,
    difficulty: str,
    core_topics: list[str],
    resume: ResumeAnalysis | None,
    total_questions: int,
    followup_cap: int,
) -> InterviewPlan:
    """Deterministic plan: the fallback when the planner LLM fails, and what
    the offline LLM stub returns.

    Warm-up first on the role's first core topic, then the resume's projects
    and skills (when a resume exists), then the remaining core topics. The
    difficulty ramps from easy up to ``difficulty``. The rationale wording
    comes from prompts/, never from this file.
    """
    if not core_topics:
        raise ValueError(f"no core topics configured for role {role!r}")
    if difficulty not in _RANK:
        raise ValueError(f"unknown difficulty {difficulty!r} (use easy/medium/hard)")
    if total_questions < 1:
        raise ValueError("total_questions must be at least 1")

    session_rank = _RANK[difficulty]
    used: set[str] = set()
    items: list[PlanItem] = []

    def _add(topic: str, kind: PlanKind, source: PlanSource) -> None:
        """Append one item unless its topic is already used (no duplicates)."""
        key = topic.strip().lower()
        if key in used:
            return
        used.add(key)
        index = len(items)
        rank = 0 if index == 0 else min(session_rank, index)
        items.append(
            PlanItem(
                topic=topic,
                kind=kind,
                source=source,
                target_difficulty=_NAME[rank],
                max_followups=followup_cap,
                project_ref=topic if kind == "resume_project" else None,
            )
        )

    _add(core_topics[0], "warmup", "default")
    # Keep one non-warmup core slot, but never at the cost of the required
    # resume_project item when the resume actually lists projects.
    resume_budget = max(0, total_questions - 2)
    if resume is not None and resume.projects and total_questions >= 2:
        resume_budget = max(1, resume_budget)
    resume_used = 0
    if resume is not None:
        for project in resume.projects:
            if resume_used >= resume_budget or len(items) >= total_questions:
                break
            _add(project.name, "resume_project", "resume")
            resume_used += 1
        for skill in [*resume.skills, *resume.probe_topics]:
            if resume_used >= resume_budget or len(items) >= total_questions:
                break
            _add(skill, "skill_topic", "resume")
            resume_used += 1
    for topic in core_topics[1:]:
        if len(items) >= total_questions:
            break
        _add(topic, "core_topic", "default")
    if len(items) != total_questions:
        raise RuntimeError(
            f"only {len(items)} distinct topics available for {total_questions} "
            f"questions (role {role!r}, {len(core_topics)} core topics)"
        )
    # The final item has to reach the chosen difficulty (validate_plan rule).
    if _RANK[items[-1].target_difficulty] != session_rank:
        items[-1].target_difficulty = _NAME[session_rank]

    return InterviewPlan(
        items=items,
        total_questions=total_questions,
        rationale=_default_rationale(
            role=role, level=level, difficulty=difficulty, items=items, resume=resume
        ),
    )


def _default_rationale(
    *,
    role: str,
    level: str,
    difficulty: str,
    items: list[PlanItem],
    resume: ResumeAnalysis | None,
) -> str:
    """Render the fallback plan's rationale from its prompt file."""
    values = {
        "role": role,
        "level": level,
        "difficulty": difficulty,
        "total": str(len(items)),
        "warmup_topic": items[0].topic,
        "core_topics": ", ".join(i.topic for i in items if i.kind == "core_topic")
        or items[0].topic,
        "projects": ", ".join(i.topic for i in items if i.kind == "resume_project") or "(none)",
        "skills": ", ".join(i.topic for i in items if i.kind == "skill_topic") or "(none)",
    }
    name = "plan_rationale_resume_v1.md" if resume is not None else "plan_rationale_v1.md"
    return render_prompt(load_prompt(name), values)
