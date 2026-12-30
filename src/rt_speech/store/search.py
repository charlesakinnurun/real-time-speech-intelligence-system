"""Query-side helpers shared by every backend.

Fusion lives here so SQLite and Postgres cannot drift: the only backend-specific parts are
"produce a ranked list of row ids" and "fetch rows by id". Everything about how those lists
are combined is common code, which is what the conformance suite asserts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

_TOKEN = re.compile(r"[A-Za-z0-9_']+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN.finditer(text)]


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in _STOP]


def to_fts_query(query: str, *, limit: int = 32) -> str:
    """Build a safe FTS5 MATCH expression from arbitrary user input.

    Users type punctuation, quotes, and ``AND``/``OR``; FTS5 treats those as syntax and
    raises. Tokenising and quoting each term is the only version of this that does not
    eventually 500 on a real query.
    """

    tokens = tokenize(query)[:limit]
    if not tokens:
        return ""
    seen: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.append(token)
    return " OR ".join(f'"{token}"' for token in seen)


def rrf_fuse(ranked_lists: Sequence[Sequence[int]], *, k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score = sum(1 / (k + rank)) over lists.

    Rank-based, so it needs no score calibration between BM25 and cosine similarity — the
    main reason this is the default rather than weighted score blending.
    """

    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for position, item in enumerate(ranked):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position + 1)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def make_snippet(text: str, query: str, *, width: int = 180) -> str:
    """A short context window around the first query term, for result rendering."""

    if not text:
        return ""
    terms = [token for token in content_tokens(query) if len(token) > 2]
    lowered = text.lower()
    position = -1
    for term in terms:
        position = lowered.find(term)
        if position >= 0:
            break
    if position < 0:
        return text[:width] + ("…" if len(text) > width else "")

    half = max(20, (width - len(terms[0] if terms else "")) // 2)
    start = max(0, position - half)
    end = min(len(text), start + width)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def dedupe(items: Iterable[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
