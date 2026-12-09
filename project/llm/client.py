"""Single wrapper for every LLM call: provider swap, .env config, token logging.

Providers
---------
- ``offline``: deterministic dev stub, needs no API key (templates in prompts/).
- ``groq``: Groq's OpenAI-compatible API (fast and cheap; default model openai/gpt-oss-120b).
- ``openai``: any OpenAI-compatible chat-completions endpoint (LLM_BASE_URL).

Prompts never live in Python: callers pass a file name from ``prompts/`` via
``load_prompt`` and fill ``{{placeholder}}`` tokens with ``render_prompt``.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger("llm.client")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Provider defaults (overridable via .env: LLM_MODEL / LLM_BASE_URL).
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-4o-mini"


class LLMUsage(BaseModel):
    """Token usage of a single LLM call."""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens for this call."""
        return self.prompt_tokens + self.completion_tokens


class LLMResult(BaseModel):
    """Text response plus usage of one LLM call."""

    text: str = Field(description="Raw model output")
    usage: LLMUsage


def load_prompt(name: str) -> str:
    """Read a prompt template file from prompts/ (never inline prompts in code)."""
    path = PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(template: str, values: dict[str, str]) -> str:
    """Fill ``{{placeholder}}`` tokens in a template.

    Raises ValueError if any placeholder remains unfilled, so prompt/config
    typos fail loudly instead of reaching the model.
    """
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{{" + key + "}}", str(value))
    leftover = re.findall(r"\{\{\s*\w+\s*\}\}", rendered)
    if leftover:
        raise ValueError(f"Unfilled prompt placeholders: {sorted(set(leftover))}")
    return rendered.strip()


class LLMClient:
    """Provider-swappable chat client; every LLM call goes through complete()."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.7,
    ) -> None:
        """Configure one provider; usage of every call is appended to usage_log."""
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.usage_log: list[LLMUsage] = []

    def complete(self, prompt: str, variables: dict[str, str] | None = None) -> LLMResult:
        """Return the model's text for one prompt and log its token usage.

        ``prompt`` is the rendered interviewer prompt. ``variables`` is passed
        through so the offline provider can pick its own template file.
        """
        if self.provider == "offline":
            text, usage = self._complete_offline(variables or {})
        elif self.provider in ("openai", "groq"):
            text, usage = self._complete_openai(prompt)
        else:
            raise ValueError(
                f"Unknown LLM_PROVIDER {self.provider!r} "
                "(use 'groq', 'offline' or 'openai')"
            )
        self.usage_log.append(usage)
        logger.info(
            "llm call provider=%s model=%s prompt_tokens=%d completion_tokens=%d total=%d",
            self.provider,
            usage.model,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
        )
        return LLMResult(text=text.strip(), usage=usage)

    def _complete_offline(self, variables: dict[str, str]) -> tuple[str, LLMUsage]:
        """Deterministic stub: render an offline template instead of calling a model."""
        mode = variables.get("mode", "opening")
        if mode == "follow-up":
            name = "offline_followup_v1.md"
        elif mode == "hint":
            name = "offline_hint_v1.md"
        elif mode == "plan":
            # The stub cannot invent a plan; it echoes the caller's default
            # plan JSON, which the plan node then validates like any reply.
            name = "offline_plan_v1.md"
        else:
            name = "offline_question_v1.md"
        return render_prompt(load_prompt(name), variables), LLMUsage(
            model="offline", prompt_tokens=0, completion_tokens=0
        )

    def _complete_openai(self, prompt: str) -> tuple[str, LLMUsage]:
        """Call an OpenAI-compatible chat-completions endpoint over HTTP."""
        url = self.base_url.rstrip("/") + "/chat/completions"
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        raw_usage = data.get("usage", {})
        usage = LLMUsage(
            model=data.get("model", self.model),
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        )
        text = data["choices"][0]["message"]["content"]
        return text, usage


_cached_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Build (once) the LLM client from .env: LLM_PROVIDER, LLM_MODEL, LLM_API_KEY, LLM_BASE_URL."""
    global _cached_client
    if _cached_client is None:
        # .env may live in project/ (preferred) or the repo root (convenient).
        load_dotenv(PROJECT_ROOT / ".env")
        load_dotenv(PROJECT_ROOT.parent / ".env")
        provider = os.getenv("LLM_PROVIDER", "offline").lower()
        if provider == "groq":
            default_base_url, default_model = GROQ_BASE_URL, GROQ_MODEL
        else:
            default_base_url, default_model = OPENAI_BASE_URL, OPENAI_MODEL
        client = LLMClient(
            provider=provider,
            model=os.getenv("LLM_MODEL") or default_model,
            api_key=os.getenv("LLM_API_KEY", ""),
            base_url=os.getenv("LLM_BASE_URL") or default_base_url,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
        )
        if provider != "offline" and not client.api_key:
            raise RuntimeError(
                f"LLM_PROVIDER={provider} requires LLM_API_KEY in project/.env "
                "(get a free Groq key at https://console.groq.com/keys; see .env.example)"
            )
        _cached_client = client
    return _cached_client


def reset_llm_client() -> None:
    """Drop the cached client so tests can re-read env vars."""
    global _cached_client
    _cached_client = None
