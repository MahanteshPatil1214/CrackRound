"""LangGraph wiring for the interview loop (Day 2: real loop, Day 3: planning).

Flow: START -> [analyze_resume] -> plan -> ask -> wait_for_answer -> guard
      -> evaluate -> adapt -> hint -> decide -> ask | end
      (a hint routes back to wait_for_answer so the candidate retries;
       guard also routes back itself: an unusable answer gets one redirect
       and the SAME question again, never a made-up score)

``analyze_resume`` runs only when the session carries resume text; a
pre-parsed analysis (--resume-json) goes straight to ``plan``.

Day 4: ``adapt`` runs the rule-based difficulty controller between evaluate
and decide, so the next question is asked at the adapted difficulty.

Day 6: ``guard`` classifies the candidate's answer (input guard) before it
is scored; the verdict lands in ``state.input_class`` and on the turn.
Handling is one redirect per question (config/input_guard.yaml); when the
budget is spent the router skips ``evaluate`` and decide advances on the
unevaluated turn.

Config is loaded once through the typed loaders in agent/config_loader.py:
levels.yaml supplies level/difficulty semantics, interview.yaml every
threshold. ``EVALUATOR=mock|real`` and ``RESUME_ANALYZER=mock|real`` in .env
select the scorer and the analyzer without any graph change.
"""
from __future__ import annotations

from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from llm.client import LLMClient, get_llm_client

from .config_loader import InterviewConfig, LevelsFile, load_interview, load_levels
from .contracts import EvaluatorProtocol
from .difficulty import DifficultyChange
from .mock_resume_analyzer import load_resume_analyzer
from .nodes import adapt as adapt_nodes
from .nodes import analyze_resume as analyze_nodes
from .nodes import ask as ask_nodes
from .nodes import decide as decide_nodes
from .nodes import end as end_nodes
from .nodes import evaluate as evaluate_nodes
from .nodes import guard as guard_nodes
from .nodes import hint as hint_nodes
from .nodes import plan as plan_nodes
from .planning import InterviewPlan
from .resume_contract import ResumeAnalysis
from .state import InterviewState, Turn


def _route_start(state: InterviewState) -> str:
    """Skip analyze_resume unless there is resume work to do."""
    if state.resume_analysis is not None:
        return "plan"  # already parsed (--resume-json)
    if (state.resume_summary or "").strip():
        return "analyze_resume"
    return "plan"


def build_graph(
    llm: LLMClient | None = None,
    evaluator: EvaluatorProtocol | None = None,
    memory: object | None = None,
    analyzer: Callable[[str], ResumeAnalysis] | None = None,
) -> CompiledStateGraph:
    """Build the compiled interview graph.

    ``llm``, ``evaluator`` and ``analyzer`` are injectable for tests; defaults
    come from .env (LLM_PROVIDER for the client, EVALUATOR=mock|real for the
    scorer, RESUME_ANALYZER=mock|real for the resume analyzer).
    ``memory`` is an optional store with ``log_llm_call()`` for token logging.
    A MemorySaver checkpointer backs LangGraph's interrupt() handshake.
    """
    levels: LevelsFile = load_levels()
    interview: InterviewConfig = load_interview()
    llm = llm or get_llm_client()
    evaluator = evaluator or evaluate_nodes.load_evaluator(memory=memory)
    analyzer = analyzer or load_resume_analyzer()

    graph: StateGraph = StateGraph(InterviewState)
    graph.add_node(
        "analyze_resume",
        analyze_nodes.make_analyze_resume_node(analyzer),
    )
    graph.add_node(
        "plan",
        # Day 4: memory lets the planner revisit weak topics from earlier sessions.
        plan_nodes.make_plan_node(llm, levels, interview, memory=memory),
    )
    graph.add_node("ask", ask_nodes.make_ask_node(llm, levels, interview))
    graph.add_node("wait_for_answer", ask_nodes.wait_for_answer)
    # Day 6: classify the answer before it reaches the evaluator.
    graph.add_node("guard", guard_nodes.make_guard_node(llm, interview))
    graph.add_node(
        "evaluate",
        evaluate_nodes.make_evaluate_node(evaluator, interview),
    )
    graph.add_node("adapt", adapt_nodes.make_adapt_node(interview))
    graph.add_node("hint", hint_nodes.make_hint_node(llm, interview))
    graph.add_node(
        "decide",
        decide_nodes.make_decide_node(interview),
    )
    graph.add_node("end", end_nodes.end)

    graph.add_conditional_edges(
        START,
        _route_start,
        {"analyze_resume": "analyze_resume", "plan": "plan"},
    )
    graph.add_edge("analyze_resume", "plan")
    graph.add_edge("plan", "ask")
    graph.add_edge("ask", "wait_for_answer")
    graph.add_edge("wait_for_answer", "guard")
    # Day 6 step 6: usable answers are scored; an unusable one is asked
    # again (redirect) or, budget spent, skips straight to decide.
    graph.add_conditional_edges(
        "guard",
        guard_nodes.route_after_guard,
        {
            "wait_for_answer": "wait_for_answer",
            "evaluate": "evaluate",
            "adapt": "adapt",
        },
    )
    graph.add_edge("evaluate", "adapt")
    graph.add_edge("adapt", "hint")
    graph.add_conditional_edges(
        "hint",
        # A pending hint means "show it and let the candidate retry the same
        # question"; otherwise the interview continues into decide.
        lambda state: "wait_for_answer" if state.pending_hint else "decide",
        {"wait_for_answer": "wait_for_answer", "decide": "decide"},
    )
    graph.add_conditional_edges(
        "decide",
        lambda state: state.next_action,
        {"ask": "ask", "end": "end"},
    )
    graph.add_edge("end", END)

    return graph.compile(
        checkpointer=MemorySaver(
            serde=JsonPlusSerializer(
                # Day 3: the plan and the resume analysis are stored as their
                # own state channels, so they must survive the checkpoint too.
                allowed_msgpack_modules=[
                    InterviewState,
                    Turn,
                    InterviewPlan,
                    ResumeAnalysis,
                    DifficultyChange,
                ]
            )
        )
    )
