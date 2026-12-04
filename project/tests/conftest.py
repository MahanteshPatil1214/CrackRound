"""Make project/ importable so tests can import the agent and llm packages."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_configure(config) -> None:
    """Register custom markers so -m integration works without warnings."""
    config.addinivalue_line(
        "markers",
        "integration: hits the real LLM/evaluator API (skipped without an API key)",
    )
