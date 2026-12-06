"""SQLite-backed memory store implementing MemoryProtocol.

Stores answers, scores, and session metadata. Tracks weak topics per user
by aggregating scores across sessions. Swap to Postgres later by writing a
new class with the same interface.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from llm.client import PROJECT_ROOT

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "crackround.db"

# Threshold below which a topic is considered "weak" for a user.
WEAK_TOPIC_THRESHOLD = 3.0

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id            TEXT PRIMARY KEY,
    user_id               TEXT NOT NULL,
    role                  TEXT NOT NULL,
    level                 TEXT NOT NULL,
    difficulty            TEXT NOT NULL,
    created_at            TEXT NOT NULL DEFAULT (datetime('now')),
    completed             INTEGER NOT NULL DEFAULT 0,
    total_prompt_tokens   INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_cost            REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

CREATE TABLE IF NOT EXISTS answers (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id),
    user_id      TEXT NOT NULL,
    question     TEXT NOT NULL,
    answer       TEXT NOT NULL,
    topic        TEXT NOT NULL DEFAULT '',
    score        REAL NOT NULL,
    scores_json  TEXT NOT NULL DEFAULT '{}',
    feedback     TEXT NOT NULL DEFAULT '',
    model_answer TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_answers_user ON answers(user_id);
CREATE INDEX IF NOT EXISTS idx_answers_session ON answers(session_id);
CREATE INDEX IF NOT EXISTS idx_answers_topic ON answers(user_id, topic);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT NOT NULL REFERENCES sessions(session_id),
    call_type          TEXT NOT NULL DEFAULT '',
    model              TEXT NOT NULL DEFAULT '',
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    cost               REAL NOT NULL DEFAULT 0.0,
    created_at         TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_llm_calls_session ON llm_calls(session_id);
"""


class SQLiteMemory:
    """SQLite memory store for the interview agent.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file. Parent directory is created
        automatically if it doesn't exist.
    """

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create tables and indexes if they don't exist.

        Also runs lightweight migrations for columns added after Day 1
        (ALTER TABLE is a no-op if the column already exists in SQLite,
        so we catch and ignore the 'duplicate column' error).
        """
        self._conn.executescript(SCHEMA_SQL)
        # Migrate existing DBs: add token/cost columns to sessions.
        for col, typedef in [
            ("total_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_cost", "REAL NOT NULL DEFAULT 0.0"),
        ]:
            try:
                self._conn.execute(
                    f"ALTER TABLE sessions ADD COLUMN {col} {typedef}"
                )
            except sqlite3.OperationalError as exc:
                if "duplicate column" in str(exc).lower():
                    pass  # column already exists — expected on re-open
                else:
                    raise
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # --- MemoryProtocol methods ---

    def save_answer(
        self,
        user_id: str,
        session_id: str,
        question: str,
        answer: str,
        score: float,
        *,
        topic: str = "",
        scores_json: str = "{}",
        feedback: str = "",
        model_answer: str = "",
    ) -> None:
        """Persist one answered turn for a user session."""
        # Ensure the session exists (upsert-style).
        self._conn.execute(
            """INSERT OR IGNORE INTO sessions (session_id, user_id, role, level, difficulty)
               VALUES (?, ?, '', '', '')""",
            (session_id, user_id),
        )
        self._conn.execute(
            """INSERT INTO answers
               (session_id, user_id, question, answer, topic, score,
                scores_json, feedback, model_answer)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, user_id, question, answer, topic, score,
             scores_json, feedback, model_answer),
        )
        self._conn.commit()

    def get_weak_topics(
        self, user_id: str, threshold: float = WEAK_TOPIC_THRESHOLD
    ) -> list[str]:
        """Return topics this user has historically scored poorly on.

        A topic is "weak" if the user's average score across all sessions
        for that topic is below the threshold.
        """
        rows = self._conn.execute(
            """SELECT topic, AVG(score) as avg_score
               FROM answers
               WHERE user_id = ? AND topic != ''
               GROUP BY topic
               HAVING AVG(score) < ?
               ORDER BY avg_score ASC""",
            (user_id, threshold),
        ).fetchall()
        return [row["topic"] for row in rows]

    # --- Extended methods (beyond MemoryProtocol) ---

    def create_session(
        self,
        session_id: str,
        user_id: str,
        role: str,
        level: str,
        difficulty: str,
    ) -> None:
        """Register a new interview session."""
        self._conn.execute(
            """INSERT OR REPLACE INTO sessions
               (session_id, user_id, role, level, difficulty)
               VALUES (?, ?, ?, ?, ?)""",
            (session_id, user_id, role, level, difficulty),
        )
        self._conn.commit()

    def complete_session(self, session_id: str) -> None:
        """Mark a session as completed."""
        self._conn.execute(
            "UPDATE sessions SET completed = 1 WHERE session_id = ?",
            (session_id,),
        )
        self._conn.commit()

    def get_history(self, user_id: str, session_id: str) -> list[dict]:
        """Return all answers for a user session, ordered by time.

        Implements MemoryProtocol.get_history. Each dict contains:
        question, answer, topic, score, scores_json, feedback,
        model_answer, created_at.
        """
        rows = self._conn.execute(
            """SELECT question, answer, topic, score, scores_json,
                      feedback, model_answer, created_at
               FROM answers
               WHERE session_id = ? AND user_id = ?
               ORDER BY id ASC""",
            (session_id, user_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_session_history(self, session_id: str) -> list[dict]:
        """Return all answers for a given session, ordered by time.

        Convenience method — does not filter by user_id. For the
        MemoryProtocol-compliant version, use get_history().
        """
        rows = self._conn.execute(
            """SELECT question, answer, topic, score, scores_json,
                      feedback, model_answer, created_at
               FROM answers
               WHERE session_id = ?
               ORDER BY id ASC""",
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_user_sessions(self, user_id: str) -> list[dict]:
        """Return all sessions for a user, most recent first."""
        rows = self._conn.execute(
            """SELECT session_id, role, level, difficulty,
                      created_at, completed
               FROM sessions
               WHERE user_id = ?
               ORDER BY created_at DESC""",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_topic_scores(self, user_id: str) -> dict[str, float]:
        """Return average score per topic across all sessions for a user."""
        rows = self._conn.execute(
            """SELECT topic, AVG(score) as avg_score
               FROM answers
               WHERE user_id = ? AND topic != ''
               GROUP BY topic
               ORDER BY topic""",
            (user_id,),
        ).fetchall()
        return {row["topic"]: round(row["avg_score"], 2) for row in rows}

    # --- Token / cost logging ---

    def log_llm_call(
        self,
        session_id: str,
        call_type: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float = 0.0,
    ) -> None:
        """Record one LLM call and update the session-level totals.

        Parameters
        ----------
        session_id : str
            The session this call belongs to.
        call_type : str
            What produced the call — ``"evaluator"`` or ``"interviewer"``.
        model : str
            Model identifier returned by the provider.
        prompt_tokens, completion_tokens : int
            Token counts from the provider's usage response.
        cost : float
            Estimated cost in USD (caller computes from a rate table).
        """
        self._conn.execute(
            """INSERT INTO llm_calls
               (session_id, call_type, model, prompt_tokens, completion_tokens, cost)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session_id, call_type, model, prompt_tokens, completion_tokens, cost),
        )
        self._conn.execute(
            """UPDATE sessions
               SET total_prompt_tokens     = total_prompt_tokens + ?,
                   total_completion_tokens  = total_completion_tokens + ?,
                   total_cost              = total_cost + ?
               WHERE session_id = ?""",
            (prompt_tokens, completion_tokens, cost, session_id),
        )
        self._conn.commit()

    def get_session_cost(self, session_id: str) -> dict:
        """Return token/cost summary for a session.

        Returns a dict with keys: total_prompt_tokens, total_completion_tokens,
        total_cost, call_count.
        """
        row = self._conn.execute(
            """SELECT total_prompt_tokens, total_completion_tokens, total_cost
               FROM sessions WHERE session_id = ?""",
            (session_id,),
        ).fetchone()
        if row is None:
            return {
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cost": 0.0,
                "call_count": 0,
            }
        call_count = self._conn.execute(
            "SELECT COUNT(*) FROM llm_calls WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        return {
            "total_prompt_tokens": row["total_prompt_tokens"],
            "total_completion_tokens": row["total_completion_tokens"],
            "total_cost": row["total_cost"],
            "call_count": call_count,
        }

    def get_session_calls(self, session_id: str) -> list[dict]:
        """Return all LLM calls for a session, ordered by time."""
        rows = self._conn.execute(
            """SELECT call_type, model, prompt_tokens, completion_tokens,
                      cost, created_at
               FROM llm_calls
               WHERE session_id = ?
               ORDER BY id ASC""",
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]
