"""Ask and wait_for_answer nodes: pick or generate the next question, collect the answer.

Day 2: opening questions come from the question bank (lightly rephrased by the
LLM, falling back to the bank text verbatim); when the bank has no match the
LLM generates one and the turn is marked ``question_id="generated"``.
Follow-ups go through agent/followup.py, which enforces the answer-link check.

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

from ..config_loader import InterviewConfig, LevelsFile
from ..followup import generate_followup
from ..state import InterviewState, Turn
from ..text_utils import truncate

logger = logging.getLogger("agent.nodes.ask")


def _previous_answer_block(state: InterviewState, max_chars: int) -> str:
    """Previous answer for the prompt, truncated for token economy."""
    if not state.history:
        return "(no previous answer - this is the first question)"
    text = state.history[-1].answer.strip() or "(candidate gave an empty answer)"
    return truncate(text, max_chars) or "(candidate gave an empty answer)"


def _bank_question(state: InterviewState):
    """First not-yet-asked bank question for this exact slot, or None."""
    exclude_ids = {turn.question_id for turn in state.history if turn.question_id}
    try:
        matches = get_questions(
            role=state.role.strip().lower(),
            level=state.level.strip().lower(),
            difficulty=state.difficulty.strip().lower(),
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
            return _ask_followup(llm, levels, interview, state)
        return _ask_opening(llm, levels, interview, state)

    return ask


def _ask_followup(
    llm: LLMClient, levels: LevelsFile, interview: InterviewConfig, state: InterviewState
) -> dict:
    """Generate one follow-up tied to the candidate's actual answer."""
    last = state.history[-1]
    if last.evaluation is None:
        raise RuntimeError("decide chose follow_up without an evaluation on the last turn")
    level_cfg = levels.levels[state.level]
    diff_cfg = levels.difficulties[state.difficulty]
    question = generate_followup(
        llm,
        role=state.role,
        level=state.level,
        level_description=level_cfg.description,
        difficulty=state.difficulty,
        difficulty_edge_cases=diff_cfg.edge_cases,
        topic=state.current_topic,
        question=last.question,
        answer=last.answer,
        evaluation=last.evaluation,
        expected_points=last.expected_points,
        interview=interview,
    )
    if not question:
        raise RuntimeError("Follow-up generator returned an empty question")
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
    """Pick a bank question (rephrased) or generate one when the bank has no match."""
    bank_q = _bank_question(state)
    if bank_q is not None:
        mode, source = "opening", bank_q.text
        expected_points, question_id = list(bank_q.expected_points), bank_q.id
    else:
        mode, source = "generate", "(none - write a new question yourself)"
        expected_points, question_id = [], "generated"

    level_cfg = levels.levels[state.level]
    diff_cfg = levels.difficulties[state.difficulty]
    topic_scope = (
        levels.topics.get(state.role.strip().lower(), {}).get(state.current_topic, "")
    )
    values = {
        "role": state.role,
        "level": state.level,
        "level_meaning": level_cfg.meaning,
        "level_focus": level_cfg.focus,
        "level_description": level_cfg.description,
        "level_question_style": level_cfg.question_style,
        "difficulty": state.difficulty,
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
    }
    prompt = render_prompt(load_prompt("interviewer_v1.md"), values)
    question = ""
    try:
        question = llm.complete(prompt, variables=values).text.strip()
    except Exception as exc:  # noqa: BLE001 - bank fallback must not kill the turn
        logger.warning("Question LLM call failed (%s); falling back", exc)
    if not question:
        if bank_q is None:
            raise RuntimeError(
                "LLM returned an empty question and the bank has no match "
                f"for {state.role}/{state.level}/{state.difficulty}/{state.current_topic}"
            )
        logger.warning("Empty rephrase; using bank question verbatim: %s", bank_q.id)
        question = bank_q.text
    return {
        "current_question": question,
        "turn_count": state.turn_count + 1,
        "is_follow_up": False,
        "current_question_id": question_id,
        "current_expected_points": expected_points,
    }


def wait_for_answer(state: InterviewState) -> dict:
    """Pause for the candidate's answer, then record the new turn in history.

    An answer of exactly "end" (case-insensitive) requests a clean finish:
    no turn is recorded and decide() ends the interview without scoring it.
    """
    answer = interrupt(
        {"question": state.current_question, "topic": state.current_topic}
    )
    text = str(answer)
    if text.strip().lower() == "end":
        return {"end_requested": True}
    turn = Turn(
        question=state.current_question,
        answer=text,
        topic=state.current_topic,
        is_follow_up=state.is_follow_up,
        question_id=state.current_question_id,
        expected_points=state.current_expected_points,
    )
    return {"history": [*state.history, turn]}
