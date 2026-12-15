"""Plan node: build the interview plan for the session (Day 3).

The planner LLM proposes the plan from the resume facts and the config;
every plan rule in agent/planning.py is re-checked in code AFTER the reply
(never trusted to the prompt). A reply that does not parse or breaks a rule
is retried once with a repair prompt, and if that fails too the
deterministic default plan takes over - an interview always starts with a
usable plan.

Nothing here is hard-coded: core topics come from config/levels.yaml, the
question count and follow-up cap from config/interview.yaml, and all prompt
wording from prompts/.

Day 4: weak topics remembered in memory (get_weak_topics) are passed to the
planner prompt, and after validation up to two of them are worked into the
plan one difficulty step easier than the last attempt. The injected plan is
re-validated and reverts to the original on any rule violation; a memory
failure never stops the interview.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from pydantic import ValidationError

from llm.client import LLMClient, load_prompt, render_prompt

from ..config_loader import InterviewConfig, LevelsFile
from ..planning import (
    InterviewPlan,
    PlanItem,
    PlanKind,
    PlanSource,
    build_default_plan,
    validate_plan,
)
from ..resume_contract import ResumeAnalysis
from ..state import InterviewState
from ..text_utils import extract_json

logger = logging.getLogger("agent.nodes.plan")


def _parse_plan(text: str) -> tuple[InterviewPlan | None, str]:
    """Parse and structurally validate one planner reply.

    Returns ``(plan, "")`` on success, otherwise ``(None, reason)``.
    """
    try:
        return InterviewPlan.model_validate(extract_json(text)), ""
    except (ValueError, ValidationError) as exc:
        return None, str(exc).replace("\n", " ")[:300]


def _prompt_values(
    state: InterviewState,
    levels: LevelsFile,
    interview: InterviewConfig,
    core_topics: list[str],
    default_plan: InterviewPlan,
    weak_topics: list[str] | None = None,
) -> dict[str, str]:
    """Every placeholder the planner prompt and the offline stub may need."""
    level_cfg = levels.levels[state.level]
    diff_cfg = levels.difficulties[state.difficulty]
    resume = state.resume_analysis
    if resume is None:
        resume_section = render_prompt(load_prompt("no_resume_v1.md"), {"role": state.role})
    else:
        resume_section = render_prompt(
            load_prompt("resume_facts_v1.md"),
            {
                "skills": ", ".join(resume.skills) or "(none)",
                "probe_topics": ", ".join(resume.probe_topics) or "(none)",
                "resume_level": resume.experience_level,
                "projects_json": json.dumps(
                    [project.model_dump() for project in resume.projects], indent=1
                ),
            },
        )
    return {
        "mode": "plan",
        "role": state.role,
        "level": state.level,
        "level_meaning": level_cfg.meaning,
        "level_focus": level_cfg.focus,
        "difficulty": state.difficulty,
        "difficulty_depth": diff_cfg.depth,
        "total_questions": str(interview.max_main_questions),
        "followup_cap": str(interview.follow_up.max_per_topic),
        "core_topics": ", ".join(core_topics),
        # Day 4: weak topics remembered from earlier sessions (none yet = fresh user)
        "weak_topics": ", ".join(weak_topics or []) or "(none)",
        "resume_section": resume_section,
        # Consumed by the offline stub and test fakes only: planner_v1.md has
        # no {{plan_json}} placeholder, so it never reaches a real model.
        "plan_json": default_plan.model_dump_json(),
    }


# Mirrors agent/planning.py: easy < medium < hard.
_DIFFICULTY_RANK = {"easy": 0, "medium": 1, "hard": 2}
_DIFFICULTY_NAME = {rank: name for name, rank in _DIFFICULTY_RANK.items()}


def _remembered_weak_topics(
    memory: object | None, user_id: str, threshold: float
) -> list[str]:
    """Weak topics from this user's earlier sessions (never raises).

    A memory failure is logged and planning continues without carried
    topics: storage trouble must never stop an interview.
    """
    getter = getattr(memory, "get_weak_topics", None)
    if getter is None:
        return []
    try:
        try:
            topics = getter(user_id, threshold=threshold)
        except TypeError:  # a backend that follows the bare MemoryProtocol
            topics = getter(user_id)
    except Exception as exc:  # noqa: BLE001 - memory must never break planning
        logger.warning("get_weak_topics failed (%s); planning without weak topics", exc)
        return []
    return [str(topic).strip() for topic in topics if str(topic).strip()]


def _weak_topic_kind(
    topic: str, core_topics: list[str], resume: ResumeAnalysis | None
) -> tuple[PlanKind, PlanSource, str, str | None] | None:
    """Map a remembered weak topic onto a plan item the validator accepts.

    Returns ``(kind, source, canonical_topic, project_ref)``; ``None`` means
    this session cannot ask the topic (neither a core topic nor on the
    resume), so it is skipped instead of invented.
    """
    key = topic.strip().lower()
    for core in core_topics:
        if core.strip().lower() == key:
            return "core_topic", "default", core, None
    if resume is not None:
        for skill in [*resume.skills, *resume.probe_topics]:
            if skill.strip().lower() == key:
                return "skill_topic", "resume", skill, None
        for project in resume.projects:
            if project.name.strip().lower() == key:
                return "resume_project", "resume", project.name, project.name
    return None


def _carry_weak_topics(
    plan: InterviewPlan,
    weak_topics: list[str],
    *,
    core_topics: list[str],
    resume: ResumeAnalysis | None,
    difficulty: str,
    followup_cap: int,
) -> tuple[InterviewPlan, list[str]]:
    """Work up to two remembered weak topics into the plan.

    Each topic is asked one difficulty step easier than the last attempt
    (the session difficulty minus one step, floored at easy). It replaces
    the first middle slot where that difficulty keeps the ramp
    non-decreasing - never the warm-up, never the final item, never the
    only resume project. A topic already in the plan is lowered a step
    instead when the ramp allows it. The caller re-validates the result and
    reverts on any rule violation.

    Returns the (possibly unchanged) plan and the topics actually carried.
    """
    if not weak_topics or len(plan.items) < 3:
        return plan, []
    target_rank = max(0, _DIFFICULTY_RANK.get(difficulty, 1) - 1)
    target_name = _DIFFICULTY_NAME[target_rank]
    items = [item.model_copy() for item in plan.items]
    carried: list[str] = []
    used_slots: set[int] = set()  # never overwrite an earlier carried topic
    last = len(items) - 1

    def _resume_projects() -> int:
        return sum(1 for item in items if item.kind == "resume_project")

    for weak in weak_topics:
        if len(carried) >= 2:
            break
        classified = _weak_topic_kind(weak, core_topics, resume)
        if classified is None:
            logger.info("Weak topic %r is not askable in this session - skipping", weak)
            continue
        kind, source, topic, project_ref = classified
        key = topic.strip().lower()
        if any(key == done.strip().lower() for done in carried):
            continue  # two remembered names can map to the same topic
        match = next(
            (i for i, item in enumerate(items) if item.topic.strip().lower() == key),
            None,
        )
        if match is not None:
            # Already planned: drop it a step when the ramp still allows it.
            used_slots.add(match)
            if match not in (0, last):
                previous = _DIFFICULTY_RANK[items[match - 1].target_difficulty]
                current = _DIFFICULTY_RANK[items[match].target_difficulty]
                if previous <= target_rank <= current:
                    items[match].target_difficulty = target_name
            carried.append(topic)
            continue
        for index in range(1, last):
            if index in used_slots:
                continue  # a previous weak topic sits here
            item = items[index]
            if item.kind == "resume_project" and _resume_projects() <= 1:
                continue  # never drop the only resume project
            previous = _DIFFICULTY_RANK[items[index - 1].target_difficulty]
            current = _DIFFICULTY_RANK[item.target_difficulty]
            if not previous <= target_rank <= current:
                continue  # this difficulty would break the ramp
            items[index] = PlanItem(
                topic=topic,
                kind=kind,
                source=source,
                target_difficulty=target_name,
                max_followups=followup_cap,
                project_ref=project_ref,
            )
            used_slots.add(index)
            carried.append(topic)
            break
        else:
            logger.info(
                "No plan slot for weak topic %r at %s - skipping", weak, target_name
            )

    if not carried:
        return plan, []
    sentence = render_prompt(
        load_prompt("plan_rationale_weak_v1.md"),
        {"weak_topics": ", ".join(carried), "weak_difficulty": target_name},
    )
    return (
        InterviewPlan(
            items=items,
            total_questions=plan.total_questions,
            rationale=f"{plan.rationale} {sentence}".strip(),
        ),
        carried,
    )


def make_plan_node(
    llm: LLMClient,
    levels: LevelsFile,
    interview: InterviewConfig,
    memory: object | None = None,
) -> Callable[[InterviewState], dict]:
    """Build the plan node: LLM plan -> code validation -> repair -> fallback.

    ``memory`` (optional) supplies weak topics from earlier sessions of the
    same user; without it the planner behaves exactly as on Day 3.
    """

    def plan(state: InterviewState) -> dict:
        """Produce the session plan and start the interview on its first topic."""
        core_topics = list(levels.topics.get(state.role.strip().lower(), {}))
        if not core_topics:
            raise RuntimeError(f"config/levels.yaml defines no topics for role {state.role!r}")
        weak_topics = _remembered_weak_topics(
            memory, state.user_id, interview.weak_topic_threshold
        )
        resume = state.resume_analysis
        default_plan = build_default_plan(
            role=state.role,
            level=state.level,
            difficulty=state.difficulty,
            core_topics=core_topics,
            resume=resume,
            total_questions=interview.max_main_questions,
            followup_cap=interview.follow_up.max_per_topic,
        )
        values = _prompt_values(
            state, levels, interview, core_topics, default_plan, weak_topics
        )

        def _rules(candidate: InterviewPlan) -> list[str]:
            return validate_plan(
                candidate,
                resume=resume,
                role=state.role,
                difficulty=state.difficulty,
                known_topics=set(core_topics),
                expected_total=interview.max_main_questions,
                followup_cap=interview.follow_up.max_per_topic,
            )

        default_errors = _rules(default_plan)
        if default_errors:
            raise RuntimeError(f"default plan is invalid: {'; '.join(default_errors)}")

        def _attempt(prompt_text: str) -> tuple[InterviewPlan | None, list[str]]:
            try:
                reply = llm.complete(prompt_text, variables=values)
            except Exception as exc:  # noqa: BLE001 - any LLM failure must fall back
                logger.warning("Planner LLM call failed (%s)", exc)
                return None, [f"planner LLM call failed: {exc}"]
            candidate, parse_error = _parse_plan(reply.text)
            if candidate is None:
                return None, [parse_error]
            return candidate, _rules(candidate)

        chosen, errors = _attempt(render_prompt(load_prompt("planner_v1.md"), values))
        if chosen is None or errors:
            logger.warning(
                "Planner reply rejected (%s); retrying once with the repair prompt",
                "; ".join(errors),
            )
            repair = render_prompt(
                load_prompt("planner_v1.md") + "\n" + load_prompt("planner_repair_v1.md"),
                values,
            )
            chosen, errors = _attempt(repair)
        if chosen is None or errors:
            logger.warning(
                "Planner reply still unusable (%s); using the deterministic default plan",
                "; ".join(errors),
            )
            chosen = default_plan
        else:
            logger.info("Planner reply accepted: %s", ", ".join(chosen.topics()))

        # Day 4: carry up to two remembered weak topics into the plan; any
        # rule the injection breaks reverts it to the validated original.
        original = chosen
        chosen, carried = _carry_weak_topics(
            chosen,
            weak_topics,
            core_topics=core_topics,
            resume=resume,
            difficulty=state.difficulty,
            followup_cap=interview.follow_up.max_per_topic,
        )
        if carried:
            errors = _rules(chosen)
            if errors:
                logger.warning(
                    "Weak-topic plan rejected (%s); keeping the original plan",
                    "; ".join(errors),
                )
                chosen, carried = original, []
            else:
                logger.info(
                    "Carried weak topics into the plan: %s", ", ".join(carried)
                )

        topics = chosen.topics()
        return {
            "plan": topics,
            "interview_plan": chosen,
            "current_topic": topics[0],
            "carried_weak_topics": carried,
            # Day 6: the session clock starts when the plan is ready; decide
            # ends the interview once end.max_minutes has passed.
            "started_at": time.time(),
        }

    return plan
