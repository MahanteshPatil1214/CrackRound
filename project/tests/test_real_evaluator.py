"""Tests for the RealEvaluator with a fake LLM that returns valid JSON."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from agent.contracts import EvaluatorInput, EvaluatorOutput
from agent.real_evaluator import RealEvaluator, _extract_json, _validate_criteria
from llm.client import LLMClient, LLMResult, LLMUsage


# --- Helpers ---

VALID_EVAL_JSON = json.dumps({
    "scores": {"correctness": 4, "depth": 3, "examples": 3, "clarity": 4},
    "evidence_quotes": ["hash function to convert the key"],
    "feedback": "Good explanation of hash maps with a concrete word-counting example. Could go deeper on collision resolution strategies.",
    "confidence": 0.8,
    "model_answer": "A hash map is a data structure that stores key-value pairs using a hash function for O(1) average lookups."
})


class FakeEvalLLMClient(LLMClient):
    """Returns a canned JSON response for evaluator tests."""

    def __init__(self, response_text: str = VALID_EVAL_JSON):
        super().__init__(provider="fake", model="fake", api_key="fake")
        self.response_text = response_text
        self.call_count = 0

    def complete(self, prompt: str, variables: dict | None = None) -> LLMResult:
        self.call_count += 1
        return LLMResult(
            text=self.response_text,
            usage=LLMUsage(model="fake", prompt_tokens=100, completion_tokens=50),
        )


def _make_input() -> EvaluatorInput:
    return EvaluatorInput(
        question="What is a hash map?",
        answer="A hash map stores key-value pairs using a hash function to convert the key into an array index for O(1) lookups.",
        rubric_type="technical_concept",
        level="fresher",
    )


# --- _extract_json tests ---

def test_extract_json_plain():
    """Plain JSON is returned as-is."""
    raw = '{"scores": {"x": 1}}'
    assert _extract_json(raw) == raw


def test_extract_json_code_fence():
    """JSON inside markdown code fences is extracted."""
    raw = '```json\n{"scores": {"x": 1}}\n```'
    assert _extract_json(raw) == '{"scores": {"x": 1}}'


def test_extract_json_with_preamble():
    """JSON with leading text is extracted."""
    raw = 'Here is my evaluation:\n{"scores": {"x": 1}}'
    assert json.loads(_extract_json(raw)) == {"scores": {"x": 1}}


# --- _validate_criteria tests ---

def test_validate_criteria_pass():
    """Matching criteria passes without error."""
    output = EvaluatorOutput(
        scores={"correctness": 3, "depth": 3, "examples": 3, "clarity": 3},
        evidence_quotes=[],
        feedback="ok",
        confidence=0.5,
        model_answer="ok",
    )
    _validate_criteria(output, ["correctness", "depth", "examples", "clarity"])


def test_validate_criteria_mismatch():
    """Wrong criteria names raise ValueError."""
    output = EvaluatorOutput(
        scores={"correctness": 3, "wrong_name": 3, "examples": 3, "clarity": 3},
        evidence_quotes=[],
        feedback="ok",
        confidence=0.5,
        model_answer="ok",
    )
    with pytest.raises(ValueError, match="Criteria mismatch"):
        _validate_criteria(output, ["correctness", "depth", "examples", "clarity"])


# --- RealEvaluator tests ---

def test_real_evaluator_happy_path():
    """RealEvaluator returns a valid EvaluatorOutput from well-formed LLM JSON."""
    fake_llm = FakeEvalLLMClient(VALID_EVAL_JSON)
    evaluator = RealEvaluator(llm=fake_llm)
    result = evaluator.evaluate(_make_input())

    assert isinstance(result, EvaluatorOutput)
    assert set(result.scores.keys()) == {"correctness", "depth", "examples", "clarity"}
    assert all(1 <= s <= 5 for s in result.scores.values())
    assert len(result.evidence_quotes) >= 1
    assert len(result.feedback) > 10
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.model_answer) > 10
    assert fake_llm.call_count == 1


def test_real_evaluator_with_code_fence():
    """RealEvaluator handles LLM output wrapped in code fences."""
    fenced = f"```json\n{VALID_EVAL_JSON}\n```"
    fake_llm = FakeEvalLLMClient(fenced)
    evaluator = RealEvaluator(llm=fake_llm)
    result = evaluator.evaluate(_make_input())
    assert isinstance(result, EvaluatorOutput)


def test_real_evaluator_retries_on_bad_json():
    """RealEvaluator retries on invalid JSON and raises after MAX_RETRIES."""
    fake_llm = FakeEvalLLMClient("this is not json at all")
    evaluator = RealEvaluator(llm=fake_llm)
    with pytest.raises(RuntimeError, match="failed after"):
        evaluator.evaluate(_make_input())
    assert fake_llm.call_count == 2  # MAX_RETRIES = 2


def test_real_evaluator_retries_on_schema_violation():
    """RealEvaluator retries when JSON is valid but doesn't match EvaluatorOutput schema."""
    bad_schema = json.dumps({"scores": {}, "feedback": "ok"})  # empty scores, missing fields
    fake_llm = FakeEvalLLMClient(bad_schema)
    evaluator = RealEvaluator(llm=fake_llm)
    with pytest.raises(RuntimeError, match="failed after"):
        evaluator.evaluate(_make_input())


def test_real_evaluator_retries_on_wrong_criteria():
    """RealEvaluator retries when criteria names don't match the rubric."""
    wrong_criteria = json.dumps({
        "scores": {"accuracy": 4, "depth": 3, "examples": 3, "clarity": 4},
        "evidence_quotes": ["test"],
        "feedback": "ok",
        "confidence": 0.8,
        "model_answer": "ok",
    })
    fake_llm = FakeEvalLLMClient(wrong_criteria)
    evaluator = RealEvaluator(llm=fake_llm)
    with pytest.raises(RuntimeError, match="failed after"):
        evaluator.evaluate(_make_input())


def test_real_evaluator_satisfies_protocol():
    """RealEvaluator is a drop-in for EvaluatorProtocol."""
    from agent.contracts import EvaluatorProtocol
    fake_llm = FakeEvalLLMClient(VALID_EVAL_JSON)
    evaluator = RealEvaluator(llm=fake_llm)
    assert isinstance(evaluator, EvaluatorProtocol)


def test_evaluator_output_average():
    """EvaluatorOutput.average() computes the mean correctly."""
    output = EvaluatorOutput(
        scores={"correctness": 4, "depth": 2, "examples": 3, "clarity": 3},
        evidence_quotes=[],
        feedback="test",
        confidence=0.5,
        model_answer="test",
    )
    assert output.average() == 3.0


def test_evaluator_output_rejects_score_out_of_range():
    """EvaluatorOutput rejects scores outside 1-5."""
    with pytest.raises(ValidationError):
        EvaluatorOutput(
            scores={"correctness": 6},
            evidence_quotes=[],
            feedback="test",
            confidence=0.5,
            model_answer="test",
        )
