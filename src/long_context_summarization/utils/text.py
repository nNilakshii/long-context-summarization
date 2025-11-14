"""Utility helpers for manipulating text prior to model inference."""

from __future__ import annotations

from typing import Iterable


def truncate_tokens(text: str, max_tokens: int | None) -> str:
    """Trim a string to the given token budget using a whitespace heuristic."""

    if not text:
        return text
    if max_tokens is None or max_tokens <= 0:
        return text

    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text

    truncated = " ".join(tokens[:max_tokens])
    return truncated + " …"


def join_with_spacing(chunks: Iterable[str]) -> str:
    """Join chunks with double newlines, removing empty fragments."""

    filtered = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
    return "\n\n".join(filtered)
