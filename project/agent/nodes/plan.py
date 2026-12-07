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
"""
from __future__ import annotations

import json
import logging
from typing import Callable

from pydantic import ValidationError

from llm.client import LLMClient, load_prompt, render_prompt

from ..config_loader import InterviewConfig, LevelsFile
from ..planning import InterviewPlan, build_default_plan, validate_plan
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
        "resume_section": resume_section,
        # Consumed by the offline stub and test fakes only: planner_v1.md has
        # no {{plan_json}} placeholder, so it never reaches a real model.
        "plan_json": default_plan.model_dump_json(),
    }


def make_plan_node(
    llm: LLMClient, levels: LevelsFile, interview: InterviewConfig
) -> Callable[[InterviewState], dict]:
    """Build the plan node: LLM plan -> code validation -> repair -> fallback."""

    def plan(state: InterviewState) -> dict:
        """Produce the session plan and start the interview on its first topic."""
        core_topics = list(levels.topics.get(state.role.strip().lower(), {}))
        if not core_topics:
            raise RuntimeError(f"config/levels.yaml defines no topics for role {state.role!r}")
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
        values = _prompt_values(state, levels, interview, core_topics, default_plan)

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

        topics = chosen.topics()
        return {"plan": topics, "interview_plan": chosen, "current_topic": topics[0]}

    return plan
