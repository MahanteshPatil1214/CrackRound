"""Ask and wait_for_answer nodes: pick or generate the next question, collect the answer.

Day 2: opening questions come from the question bank (lightly rephrased by the
LLM, falling back to the bank text verbatim); when the bank has no match the
LLM generates one and the turn is marked ``question_id="generated"``.
Follow-ups go through agent/followup.py, which enforces the answer-link check.

Day 3: the current plan item drives the turn. It fixes the depth
(``target_difficulty``), a ``warmup`` item opens with a greeting plus an easy
question, a ``skill_topic`` gets its scope from the candidate's own resume,
and a ``resume_project`` item asks about a project they actually built -
never inventing facts beyond the ResumeAnalysis held in state.

``wait_for_answer`` still uses LangGraph's ``interrupt()`` so the agent core
stays UI-free: the terminal runner (or a test) resumes with
``Command(resume=<answer>)``. Resuming with exactly "end" marks the session
for a clean finish without scoring that turn.
"""
from __future__ import annotations

import logging
from typing import Callable

from langgraph.types import interrupt

from llm.client import LLMClient, load_prompt, render_prompt
from tools.question_bank import get_questions
from tools.quality_checks import regenerate_once

from ..config_loader import InterviewConfig, LevelsFile
from ..followup import generate_followup
from ..planning import PlanItem
from ..resume_contract import ResumeAnalysis, ResumeProject
from ..state import InterviewState, Turn
from ..text_utils import extract_json, truncate

logger = logging.getLogger("agent.nodes.ask")


def _previous_answer_block(state: InterviewState, max_chars: int) -> str:
    """Previous answer for the prompt, truncated for token economy."""
    if not state.history:
        return "(no previous answer - this is the first question)"
    text = state.history[-1].answer.strip() or "(candidate gave an empty answer)"
    return truncate(text, max_chars) or "(candidate gave an empty answer)"


def _plan_item(state: InterviewState) -> PlanItem | None:
    """Plan item for the current topic, or None for a state built without a plan."""
    if state.interview_plan is None:
        return None
    return state.interview_plan.item_for(state.current_topic)


def _difficulty_for(state: InterviewState) -> str:
    """Depth for this turn: the controller's live difficulty, else the plan's.

    The plan item's ``target_difficulty`` is only the START value (it drives
    the ramp until the adapt node changes difficulty); once state carries a
    ``current_difficulty`` the controller is in charge and the ask node uses it
    for both bank lookup and question generation.
    """
    if state.current_difficulty:
        return state.current_difficulty
    item = _plan_item(state)
    return item.target_difficulty if item else state.difficulty


def _bank_question(state: InterviewState, difficulty: str):
    """First not-yet-asked bank question for this exact slot, or None."""
    exclude_ids = {turn.question_id for turn in state.history if turn.question_id}
    try:
        matches = get_questions(
            role=state.role.strip().lower(),
            level=state.level.strip().lower(),
            difficulty=difficulty.strip().lower(),
            topic=state.current_topic,
            exclude_ids=exclude_ids,
        )
    except FileNotFoundError as exc:
        logger.warning("Question bank unavailable (%s); generating instead", exc)
        return None
    return matches[0] if matches else None


def make_ask_node(
    llm: LLMClient, levels: LevelsFile, interview: InterviewConfig
) -> Callable[[InterviewState], dict]:
    """Build the ask node: bank question, LLM generation, or a follow-up."""

    def ask(state: InterviewState) -> dict:
        """Ask the next question for the current topic (opening or follow-up)."""
        if state.decision == "follow_up":
            updates = _ask_followup(llm, levels, interview, state)
        else:
            updates = _ask_opening(llm, levels, interview, state)
        # New question: the hint budget, any stale neutral line and the
        # input-guard redirect budget all start over.
        updates["hints_used"] = 0
        updates["neutral_line"] = ""
        updates["redirects_used"] = 0
        updates["pending_redirect"] = ""
        return updates

    return ask


def _ask_followup(
    llm: LLMClient, levels: LevelsFile, interview: InterviewConfig, state: InterviewState
) -> dict:
    """Generate one follow-up tied to the candidate's actual answer.

    Day 6 resilience: when follow-up generation fails outright, the turn
    falls back to a normal opening question instead of crashing - the
    interview must live on without a follow-up.
    """
    last = state.history[-1]
    if last.evaluation is None:
        raise RuntimeError("decide chose follow_up without an evaluation on the last turn")
    difficulty = _difficulty_for(state)
    level_cfg = levels.levels[state.level]
    diff_cfg = levels.difficulties[difficulty]
    question = ""
    try:
        question = generate_followup(
            llm,
            role=state.role,
            level=state.level,
            level_description=level_cfg.description,
            difficulty=difficulty,
            difficulty_edge_cases=diff_cfg.edge_cases,
            topic=state.current_topic,
            question=last.question,
            answer=last.answer,
            evaluation=last.evaluation,
            expected_points=last.expected_points,
            interview=interview,
        )
    except Exception as exc:  # noqa: BLE001 - a live interview never dies here
        logger.warning(
            "Follow-up generation failed (%s); falling back to an opening question", exc
        )
    if not question:
        # No follow-up question available: ask a normal opening (bank or
        # generated) on this topic rather than ending or raising.
        logger.warning("No follow-up question produced; asking an opening instead")
        return _ask_opening(llm, levels, interview, state)
    return {
        "current_question": question,
        "turn_count": state.turn_count + 1,
        "is_follow_up": True,
        "current_question_id": "",
        "current_expected_points": [],
    }


def _ask_opening(
    llm: LLMClient, levels: LevelsFile, interview: InterviewConfig, state: InterviewState
) -> dict:
    """Ask the plan's next opening question: project, bank, or generated."""
    item = _plan_item(state)
    difficulty = _difficulty_for(state)
    if item is not None and item.kind == "resume_project":
        return _ask_resume_project(llm, levels, interview, state, item, difficulty)

    bank_q = _bank_question(state, difficulty)
    if bank_q is not None:
        source, expected_points, question_id = (
            bank_q.text,
            list(bank_q.expected_points),
            bank_q.id,
        )
        mode = "opening"
    else:
        source, expected_points, question_id = (
            "(none - write a new question yourself)",
            [],
            "generated",
        )
        mode = "generate"
    if item is not None and item.kind == "warmup":
        mode = "warmup"

    level_cfg = levels.levels[state.level]
    diff_cfg = levels.difficulties[difficulty]
    topic_scope = _topic_scope(levels, state, item)
    values = {
        "role": state.role,
        "level": state.level,
        "level_meaning": level_cfg.meaning,
        "level_focus": level_cfg.focus,
        "level_description": level_cfg.description,
        "level_question_style": level_cfg.question_style,
        "difficulty": difficulty,
        "difficulty_depth": diff_cfg.depth,
        "difficulty_expected_reasoning": diff_cfg.expected_reasoning,
        "difficulty_edge_cases": diff_cfg.edge_cases,
        "topic": state.current_topic,
        "topic_scope": topic_scope,
        "turn_count": str(state.turn_count + 1),
        "mode": mode,
        "source_question": source,
        "expected_points": "; ".join(expected_points) or "(none)",
        "previous_answer": _previous_answer_block(state, interview.answers.max_chars_for_context),
        "intro_line": render_prompt(
            load_prompt("intro_line_v1.md"),
            {"role": state.role, "level": state.level, "difficulty": difficulty},
        ),
    }
    prompt = render_prompt(load_prompt("interviewer_v2.md"), values)
    question = ""
    # Day 6 resilience: retry the call once on failure, THEN fall back to
    # the bank question / offline template below - never a stack trace.
    for attempt in (1, 2):
        try:
            question = llm.complete(prompt, variables=values).text.strip()
            # Day 6: a message the linter flags is regenerated exactly once.
            if question:
                question = regenerate_once(llm, prompt, values, question)
        except Exception as exc:  # noqa: BLE001 - bank fallback must not kill the turn
            logger.warning(
                "Question LLM call failed (attempt %d/2) (%s)", attempt, exc
            )
            question = ""
        if question:
            break
    if not question:
        if bank_q is None:
            # LLM down and no bank slot: ask the deterministic template from
            # prompts/ so a network blip never kills a live interview.
            logger.warning(
                "LLM gave no question and the bank has no match for %s/%s/%s/%s; "
                "using the offline question template",
                state.role, state.level, difficulty, state.current_topic,
            )
            question = render_prompt(load_prompt("offline_question_v1.md"), values)
            if mode == "warmup":
                question = f"{values['intro_line'].strip()} {question}"
        else:
            logger.warning("Empty rephrase; using bank question verbatim: %s", bank_q.id)
            question = bank_q.text
    return {
        "current_question": question,
        "turn_count": state.turn_count + 1,
        "is_follow_up": False,
        "current_question_id": question_id,
        "current_expected_points": expected_points,
    }


def _topic_scope(levels: LevelsFile, state: InterviewState, item: PlanItem | None) -> str:
    """Scope for the prompt: config topic text, else the resume skill's scope."""
    scope = levels.topics.get(state.role.strip().lower(), {}).get(state.current_topic, "")
    if scope or item is None or item.kind != "skill_topic":
        return scope
    return render_prompt(
        load_prompt("skill_scope_v1.md"),
        {"skill": state.current_topic, "role": state.role, "level": state.level},
    )


def _find_project(analysis: ResumeAnalysis | None, ref: str) -> ResumeProject | None:
    """The resume project a plan item points at (exact, then case-insensitive)."""
    if analysis is None or not ref:
        return None
    for project in analysis.projects:
        if project.name == ref:
            return project
    key = ref.strip().lower()
    for project in analysis.projects:
        if project.name.strip().lower() == key:
            return project
    return None


def _normalise_points(
    points: list[str], project: ResumeProject, analysis: ResumeAnalysis | None
) -> list[str]:
    """Keep 3-5 grading points, topping up from resume facts when needed."""
    kept = [p.strip() for p in points if p and p.strip()][:5]
    if len(kept) >= 3:
        return kept
    facts = list(project.tech_stack)
    if analysis is not None:
        facts += [*analysis.probe_topics, *analysis.skills]
    for fact in facts:
        if len(kept) >= 3:
            break
        value = fact.strip()
        if value and value not in kept:
            kept.append(value)
    return kept


def _parse_project_reply(
    text: str, project: ResumeProject, analysis: ResumeAnalysis | None
) -> tuple[str, list[str]]:
    """Parse the model's {"question", "expected_points"} reply for a project."""
    data = extract_json(text)
    question = str(data.get("question", "")).strip()
    if not question:
        raise ValueError("empty question in the project reply")
    raw_points = data.get("expected_points", [])
    points = [str(p) for p in raw_points] if isinstance(raw_points, list) else []
    return question, _normalise_points(points, project, analysis)


def _ask_resume_project(
    llm: LLMClient,
    levels: LevelsFile,
    interview: InterviewConfig,
    state: InterviewState,
    item: PlanItem,
    difficulty: str,
) -> dict:
    """Ask one question about a project the candidate really built (Day 3)."""
    project = _find_project(state.resume_analysis, item.project_ref or item.topic)
    if project is None:
        raise RuntimeError(
            f"plan item '{item.topic}' points at project "
            f"'{item.project_ref}' that is not in the resume analysis"
        )
    level_cfg = levels.levels[state.level]
    diff_cfg = levels.difficulties[difficulty]
    values = {
        "mode": "resume_project",
        "role": state.role,
        "level": state.level,
        "level_meaning": level_cfg.meaning,
        "level_focus": level_cfg.focus,
        "level_description": level_cfg.description,
        "level_question_style": level_cfg.question_style,
        "difficulty": difficulty,
        "difficulty_depth": diff_cfg.depth,
        "difficulty_expected_reasoning": diff_cfg.expected_reasoning,
        "difficulty_edge_cases": diff_cfg.edge_cases,
        "topic": project.name,
        "turn_count": str(state.turn_count + 1),
        "project_name": project.name,
        "project_description": project.description,
        "project_tech": ", ".join(project.tech_stack) or "(not listed on the resume)",
        "previous_answer": _previous_answer_block(
            state, interview.answers.max_chars_for_context
        ),
    }
    question, points = "", []
    try:
        reply = llm.complete(
            render_prompt(load_prompt("resume_project_v1.md"), values), variables=values
        )
        question, points = _parse_project_reply(
            reply.text, project, state.resume_analysis
        )
    except Exception as exc:  # noqa: BLE001 - a bad reply must not kill the turn
        logger.warning("Resume-project reply unusable (%s); using the template", exc)
    if not question:
        question = render_prompt(load_prompt("resume_project_fallback_v1.md"), values)
        points = _normalise_points([], project, state.resume_analysis)
    return {
        "current_question": question,
        "turn_count": state.turn_count + 1,
        "is_follow_up": False,
        "current_question_id": "resume_project",
        "current_expected_points": points,
    }


def wait_for_answer(state: InterviewState) -> dict:
    """Pause for the candidate's answer, then record the new turn in history.

    An answer of exactly "end" (case-insensitive) requests a clean finish:
    no turn is recorded and decide() ends the interview without scoring it.
    """
    answer = interrupt(
        {
            "question": state.current_question,
            "topic": state.current_topic,
            # Day 4: a pending hint rides along so the runner can show it
            # before the candidate retries the same question.
            "hint": state.pending_hint,
            # Day 6: an unusable answer rides along with its redirect line,
            # so the runner can show it before the question is asked again.
            "redirect": state.pending_redirect,
        }
    )
    text = str(answer)
    if text.strip().lower() == "end":
        return {
            "end_requested": True,
            "pending_hint": "",
            "pending_redirect": "",
        }
    turn = Turn(
        question=state.current_question,
        answer=text,
        topic=state.current_topic,
        is_follow_up=state.is_follow_up,
        question_id=state.current_question_id,
        expected_points=state.current_expected_points,
    )
    return {
        "history": [*state.history, turn],
        "pending_hint": "",
        "pending_redirect": "",
    }
