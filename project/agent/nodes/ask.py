"""Ask and wait_for_answer nodes: produce the next question, then collect the answer.

``wait_for_answer`` uses LangGraph's ``interrupt()`` so the agent core stays
UI-free: the terminal runner (or a test) resumes the graph with
``Command(resume=<answer>)``.
"""
from __future__ import annotations

from typing import Callable

from langgraph.types import interrupt

from llm.client import LLMClient, load_prompt, render_prompt

from ..state import InterviewState, Turn

MAX_PREVIOUS_ANSWER_CHARS = 600


def _previous_answer_block(state: InterviewState) -> str:
    """Previous answer for follow-up prompts, truncated for token economy."""
    if not state.history:
        return "(no previous answer - this is the first question)"
    text = state.history[-1].answer.strip() or "(candidate gave an empty answer)"
    if len(text) > MAX_PREVIOUS_ANSWER_CHARS:
        return text[:MAX_PREVIOUS_ANSWER_CHARS] + " ..."
    return text


def make_ask_node(
    llm: LLMClient, levels_cfg: dict
) -> Callable[[InterviewState], dict]:
    """Build the ask node: render prompts/interviewer_v1.md and call the LLM."""

    def ask(state: InterviewState) -> dict:
        """Ask the next question for the current topic (opening or follow-up)."""
        mode = "follow-up" if state.decision == "follow_up" else "opening"
        topic_scope = (
            levels_cfg.get("topics", {})
            .get(state.role.strip().lower(), {})
            .get(state.current_topic, "")
        )
        values = {
            "role": state.role,
            "level": state.level,
            "level_meaning": levels_cfg["levels"][state.level]["meaning"],
            "level_focus": levels_cfg["levels"][state.level]["focus"],
            "difficulty": state.difficulty,
            "difficulty_depth": levels_cfg["difficulties"][state.difficulty]["depth"],
            "topic": state.current_topic,
            "topic_scope": topic_scope,
            "turn_count": str(state.turn_count + 1),
            "mode": mode,
            "previous_answer": _previous_answer_block(state),
        }
        prompt = render_prompt(load_prompt("interviewer_v1.md"), values)
        question = llm.complete(prompt, variables=values).text.strip()
        if not question:
            raise RuntimeError("LLM returned an empty question")
        return {
            "current_question": question,
            "turn_count": state.turn_count + 1,
            "is_follow_up": mode == "follow-up",
        }

    return ask


def wait_for_answer(state: InterviewState) -> dict:
    """Pause for the candidate's answer, then record the new turn in history."""
    answer = interrupt(
        {"question": state.current_question, "topic": state.current_topic}
    )
    turn = Turn(
        question=state.current_question,
        answer=str(answer),
        topic=state.current_topic,
        is_follow_up=state.is_follow_up,
    )
    return {"history": [*state.history, turn]}
