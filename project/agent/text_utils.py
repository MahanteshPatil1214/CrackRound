"""Small text helpers shared by the interview nodes (Day 2)."""
from __future__ import annotations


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
