"""LLM client configuration: provider defaults and prompt rendering."""
from __future__ import annotations

import pytest

from llm.client import (
    GROQ_BASE_URL,
    GROQ_MODEL,
    get_llm_client,
    render_prompt,
    reset_llm_client,
)


def test_groq_provider_gets_groq_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_PROVIDER=groq fills base URL and model when .env leaves them empty."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "gsk_test_key")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_BASE_URL", "")
    reset_llm_client()
    try:
        client = get_llm_client()
        assert client.provider == "groq"
        assert client.base_url == GROQ_BASE_URL
        assert client.model == GROQ_MODEL
    finally:
        reset_llm_client()


def test_groq_without_api_key_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing key raises a clear error pointing at .env.example."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "")
    reset_llm_client()
    try:
        with pytest.raises(RuntimeError, match="LLM_API_KEY"):
            get_llm_client()
    finally:
        reset_llm_client()


def test_render_prompt_rejects_unfilled_placeholders() -> None:
    """A placeholder typo fails instead of silently reaching the model."""
    with pytest.raises(ValueError, match="missing"):
        render_prompt("Hi {{name}}, bye {{missing}}", {"name": "Asha"})
