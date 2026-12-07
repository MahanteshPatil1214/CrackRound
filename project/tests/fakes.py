"""Deterministic fakes for tests: no network, no API keys."""
from __future__ import annotations

from langgraph.types import Command

from llm.client import LLMResult, LLMUsage


class FakeLLMClient:
    """Stands in for LLMClient: numbered canned questions, records every call."""

    def __init__(self) -> None:
        """Start an empty call log."""
        self.calls: list[dict] = []

    def complete(self, prompt: str, variables: dict[str, str] | None = None) -> LLMResult:
        """Return a canned reply and record the prompt and variables.

        Planner calls (mode "plan") echo the caller's default plan JSON - a
        stand-in for a model that answers correctly; every other mode gets a
        numbered canned question built from the topic it was given.
        """
        variables = variables or {}
        self.calls.append({"prompt": prompt, "variables": variables})
        mode = variables.get("mode", "opening")
        topic = variables.get("topic", "?")
        if mode == "plan":
            text = variables.get("plan_json", "{}")
        else:
            text = f"{mode} fake question #{len(self.calls)} on {topic}"
        return LLMResult(
            text=text,
            usage=LLMUsage(model="fake", prompt_tokens=0, completion_tokens=0),
        )


def run_scripted(graph, inputs: dict, answers: list[str]) -> dict:
    """Run the graph with a scripted answer list; return final state values."""
    config = {"configurable": {"thread_id": inputs.get("session_id", "test_session")}}
    result = graph.invoke(inputs, config)
    for answer in answers:
        if "__interrupt__" not in result:
            break
        result = graph.invoke(Command(resume=answer), config)
    return graph.get_state(config).values
