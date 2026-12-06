"""Tests for the SQLite memory store."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from memory import MemoryProtocol
from memory.sqlite_store import SQLiteMemory


@pytest.fixture
def mem(tmp_path: Path) -> SQLiteMemory:
    """Create a fresh in-memory-like SQLite store in a temp directory."""
    db_path = tmp_path / "test.db"
    store = SQLiteMemory(db_path=db_path)
    yield store
    store.close()


class TestSaveAndRetrieve:
    """save_answer + get_session_history round-trip."""

    def test_save_and_retrieve_answer(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.save_answer(
            user_id="u1",
            session_id="s1",
            question="What is a hash map?",
            answer="It stores key-value pairs.",
            score=3.5,
            topic="data_structures",
            feedback="Decent but shallow.",
        )
        history = mem.get_session_history("s1")
        assert len(history) == 1
        assert history[0]["question"] == "What is a hash map?"
        assert history[0]["score"] == 3.5
        assert history[0]["topic"] == "data_structures"

    def test_multiple_answers_in_order(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        for i in range(3):
            mem.save_answer("u1", "s1", f"Q{i}", f"A{i}", float(i + 1))
        history = mem.get_session_history("s1")
        assert len(history) == 3
        assert [h["question"] for h in history] == ["Q0", "Q1", "Q2"]


class TestWeakTopics:
    """get_weak_topics aggregates across sessions."""

    def test_weak_topic_detected(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        # Low scores on databases
        mem.save_answer("u1", "s1", "Q1", "A1", 2.0, topic="databases_sql")
        mem.save_answer("u1", "s1", "Q2", "A2", 2.5, topic="databases_sql")
        # Good scores on data_structures
        mem.save_answer("u1", "s1", "Q3", "A3", 4.0, topic="data_structures")

        weak = mem.get_weak_topics("u1")
        assert "databases_sql" in weak
        assert "data_structures" not in weak

    def test_no_weak_topics_when_all_good(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.save_answer("u1", "s1", "Q1", "A1", 4.0, topic="rest_apis")
        assert mem.get_weak_topics("u1") == []

    def test_weak_topics_across_sessions(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.create_session("s2", "u1", "backend", "fresher", "medium")
        mem.save_answer("u1", "s1", "Q1", "A1", 2.0, topic="rest_apis")
        mem.save_answer("u1", "s2", "Q2", "A2", 2.5, topic="rest_apis")
        weak = mem.get_weak_topics("u1")
        assert "rest_apis" in weak

    def test_empty_topic_excluded(self, mem: SQLiteMemory):
        """Answers with empty topic string are ignored in weak topic calculation."""
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.save_answer("u1", "s1", "Q1", "A1", 1.0, topic="")
        assert mem.get_weak_topics("u1") == []


class TestSessionManagement:
    """create_session, complete_session, get_user_sessions."""

    def test_create_and_list_sessions(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.create_session("s2", "u1", "frontend", "junior", "medium")
        sessions = mem.get_user_sessions("u1")
        assert len(sessions) == 2
        assert {s["session_id"] for s in sessions} == {"s1", "s2"}

    def test_complete_session(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.complete_session("s1")
        sessions = mem.get_user_sessions("u1")
        assert sessions[0]["completed"] == 1

    def test_different_users_isolated(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.create_session("s2", "u2", "frontend", "junior", "hard")
        assert len(mem.get_user_sessions("u1")) == 1
        assert len(mem.get_user_sessions("u2")) == 1


class TestTopicScores:
    """get_topic_scores returns averages per topic."""

    def test_topic_score_average(self, mem: SQLiteMemory):
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.save_answer("u1", "s1", "Q1", "A1", 2.0, topic="databases_sql")
        mem.save_answer("u1", "s1", "Q2", "A2", 4.0, topic="databases_sql")
        scores = mem.get_topic_scores("u1")
        assert scores["databases_sql"] == 3.0


class TestAutoSessionCreation:
    """save_answer creates a stub session if one doesn't exist."""

    def test_save_without_explicit_session(self, mem: SQLiteMemory):
        mem.save_answer("u1", "auto_session", "Q1", "A1", 3.0)
        history = mem.get_session_history("auto_session")
        assert len(history) == 1


class TestMemoryProtocolConformance:
    """SQLiteMemory satisfies MemoryProtocol at runtime."""

    def test_isinstance_check(self, mem: SQLiteMemory):
        """isinstance(SQLiteMemory(), MemoryProtocol) must be True."""
        assert isinstance(mem, MemoryProtocol)

    def test_get_history(self, mem: SQLiteMemory):
        """get_history returns answers filtered by user_id and session_id."""
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.create_session("s2", "u2", "frontend", "junior", "medium")
        mem.save_answer("u1", "s1", "Q1", "A1", 3.0, topic="data_structures")
        mem.save_answer("u2", "s2", "Q2", "A2", 4.0, topic="rest_apis")

        history = mem.get_history("u1", "s1")
        assert len(history) == 1
        assert history[0]["question"] == "Q1"

        # Other user's data not leaked.
        assert mem.get_history("u1", "s2") == []
        assert mem.get_history("u2", "s1") == []


class TestTokenCostLogging:
    """log_llm_call, get_session_cost, get_session_calls round-trip."""

    def test_log_and_retrieve_calls(self, mem: SQLiteMemory):
        """log_llm_call inserts rows and get_session_calls returns them."""
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.log_llm_call("s1", "evaluator", "gpt-oss-120b", 200, 50, 0.001)
        mem.log_llm_call("s1", "interviewer", "gpt-oss-120b", 150, 80, 0.0008)

        calls = mem.get_session_calls("s1")
        assert len(calls) == 2
        assert calls[0]["call_type"] == "evaluator"
        assert calls[0]["prompt_tokens"] == 200
        assert calls[1]["call_type"] == "interviewer"
        assert calls[1]["completion_tokens"] == 80

    def test_session_cost_summary(self, mem: SQLiteMemory):
        """Session-level totals accumulate across multiple log_llm_call invocations."""
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.log_llm_call("s1", "evaluator", "m1", 100, 50, 0.01)
        mem.log_llm_call("s1", "evaluator", "m1", 200, 100, 0.02)

        cost = mem.get_session_cost("s1")
        assert cost["total_prompt_tokens"] == 300
        assert cost["total_completion_tokens"] == 150
        assert abs(cost["total_cost"] - 0.03) < 1e-9
        assert cost["call_count"] == 2

    def test_session_cost_empty(self, mem: SQLiteMemory):
        """get_session_cost returns zeros for a session with no LLM calls."""
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        cost = mem.get_session_cost("s1")
        assert cost["total_prompt_tokens"] == 0
        assert cost["call_count"] == 0

    def test_session_cost_nonexistent(self, mem: SQLiteMemory):
        """get_session_cost returns zeros for a nonexistent session."""
        cost = mem.get_session_cost("no_such_session")
        assert cost["total_prompt_tokens"] == 0
        assert cost["call_count"] == 0

    def test_calls_isolated_between_sessions(self, mem: SQLiteMemory):
        """LLM calls for one session don't leak into another's summary."""
        mem.create_session("s1", "u1", "backend", "fresher", "easy")
        mem.create_session("s2", "u1", "backend", "fresher", "medium")
        mem.log_llm_call("s1", "evaluator", "m1", 100, 50)
        mem.log_llm_call("s2", "evaluator", "m1", 200, 80)

        assert mem.get_session_cost("s1")["total_prompt_tokens"] == 100
        assert mem.get_session_cost("s2")["total_prompt_tokens"] == 200
        assert len(mem.get_session_calls("s1")) == 1
        assert len(mem.get_session_calls("s2")) == 1

    def test_log_to_missing_session_raises_integrity_error(self, mem: SQLiteMemory):
        """log_llm_call for a nonexistent session raises IntegrityError (FK).

        In production, _log_usage() catches this silently so evaluation is
        never interrupted by a logging failure. This test documents that the
        DB enforces the FK constraint — the caller must handle the error.
        """
        import sqlite3
        with pytest.raises(sqlite3.IntegrityError):
            mem.log_llm_call("no_such_session", "evaluator", "m1", 100, 50)
