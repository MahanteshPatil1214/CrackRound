"""Small text helpers shared by the interview nodes (Day 2)."""
from __future__ import annotations

import json


def extract_json(text: str) -> dict:
    """First ``{...}`` object in an LLM reply, skipping code fences and prose.

    Raises ValueError when the reply contains nothing parseable, so callers
    can fall back to a deterministic answer instead of crashing.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the response")
    return json.loads(text[start : end + 1])


def truncate(text: str, max_chars: int) -> str:
    """Cut ``text`` to at most ``max_chars`` characters, marking the cut.

    Safe for prompt injection points: never raises, never returns more than
    ``max_chars`` characters (the marker is included inside the limit).
    """
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 4:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 4].rstrip() + " ..."


def word_count(text: str) -> int:
    """Number of whitespace-separated words (0 for blank text)."""
    return len(text.split())
