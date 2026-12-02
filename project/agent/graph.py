"""LangGraph wiring for the interview loop.

Flow: START -> plan -> ask -> wait_for_answer -> evaluate -> decide -> ask | end
"""
from __future__ import annotations

from pathlib import Path

import yaml
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from llm.client import PROJECT_ROOT, LLMClient, get_llm_client

from .contracts import EvaluatorProtocol
from .nodes import ask as ask_nodes
from .nodes import decide as decide_nodes
from .nodes import end as end_nodes
from .nodes import evaluate as evaluate_nodes
from .nodes import plan as plan_nodes
from .state import InterviewState, Turn

CONFIG_PATH = PROJECT_ROOT / "config" / "levels.yaml"


def load_levels_config(path: Path = CONFIG_PATH) -> dict:
    """Load level/difficulty semantics and interview limits from levels.yaml."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_graph(
    llm: LLMClient | None = None, evaluator: EvaluatorProtocol | None = None
) -> CompiledStateGraph:
    """Build the compiled interview graph.

    ``llm`` and ``evaluator`` are injectable for tests; defaults come from
    .env (LLM_PROVIDER for the client, EVALUATOR=mock|real for the scorer).
    A MemorySaver checkpointer backs LangGraph's interrupt() handshake.
    """
    config = load_levels_config()
    llm = llm or get_llm_client()
    evaluator = evaluator or evaluate_nodes.load_evaluator()
    limits = config["interview"]

    graph: StateGraph = StateGraph(InterviewState)
    graph.add_node("plan", plan_nodes.plan)
    graph.add_node("ask", ask_nodes.make_ask_node(llm, config))
    graph.add_node("wait_for_answer", ask_nodes.wait_for_answer)
    graph.add_node(
        "evaluate",
        evaluate_nodes.make_evaluate_node(evaluator, limits["pass_score"]),
    )
    graph.add_node(
        "decide",
        decide_nodes.make_decide_node(limits["max_questions"], limits["pass_score"]),
    )
    graph.add_node("end", end_nodes.end)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "ask")
    graph.add_edge("ask", "wait_for_answer")
    graph.add_edge("wait_for_answer", "evaluate")
    graph.add_edge("evaluate", "decide")
    graph.add_conditional_edges(
        "decide",
        lambda state: state.next_action,
        {"ask": "ask", "end": "end"},
    )
    graph.add_edge("end", END)

    return graph.compile(
        checkpointer=MemorySaver(
            serde=JsonPlusSerializer(allowed_msgpack_modules=[InterviewState, Turn])
        )
    )
