"""Observation engineering: sentence-aligned truncation, turn budget status, and dup checks."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from search_r1.metrics import normalize_title
from search_r1.retrieval.base import RetrievedDoc

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Common abbreviations that end in a period without ending a sentence
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|Ft|No|Fig|Vol|vs|etc|Inc|Ltd|Corp|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|U\.S|U\.K|U\.N|E\.U|Ph\.D|B\.A|M\.A)\.$",
    re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"(?:^|\s)[A-Z]\.$")


def split_sentences(text: str) -> list[str]:
    """Split Wikipedia paragraph text into complete sentences without breaking abbreviations."""
    clean = _WS_RE.sub(" ", (text or "")).strip()
    if not clean:
        return []

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", clean)
    merged: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged and (_ABBREV_RE.search(merged[-1]) or _INITIAL_RE.search(merged[-1])):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def truncate_to_complete_sentences(text: str, max_words: int = 100) -> str:
    """Truncate text to complete sentences within `max_words` so entities are never severed.

    If even the first sentence exceeds `max_words`, falls back to a clean word-level cut
    ending with `...` so the hard token budget is still respected.
    """
    sentences = split_sentences(text)
    if not sentences:
        return ""

    kept: list[str] = []
    word_count = 0
    for sent in sentences:
        w = len(sent.split())
        if kept and word_count + w > max_words:
            break
        if not kept and w > max_words:
            words = sent.split()[:max_words]
            return " ".join(words).rstrip(",;:") + "..."
        kept.append(sent)
        word_count += w
    return " ".join(kept)


def query_jaccard(q1: str, q2: str) -> float:
    """Compute normalized token-set Jaccard similarity between two search queries."""
    s1 = set(_TOKEN_RE.findall((q1 or "").lower()))
    s2 = set(_TOKEN_RE.findall((q2 or "").lower()))
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / float(len(s1 | s2))


def find_duplicate_query_turn(
    query: str,
    previous_queries: Sequence[str],
    threshold: float = 0.85,
) -> int | None:
    """Return 1-indexed turn number if `query` duplicates any earlier query, else None."""
    for idx, prev in enumerate(previous_queries, start=1):
        if query_jaccard(query, prev) >= threshold:
            return idx
    return None


def format_observation_block(
    docs: Sequence[RetrievedDoc],
    *,
    max_doc_words: int = 100,
    searches_used: int | None = None,
    max_search_calls: int | None = None,
    duplicate_of_turn: int | None = None,
    seen_titles: Iterable[str] = (),
) -> str:
    """Format retrieved passages into `<information>...</information>` block.

    Used identically by Multi-Turn Agent (with status line) and Single-Turn RAG
    (`searches_used=None`, omitting the multi-turn status line).
    """
    seen_norm = {normalize_title(t) for t in seen_titles if normalize_title(t)}
    lines: list[str] = ["<information>"]

    if duplicate_of_turn is not None:
        lines.append(
            f"[Notice: Query duplicates Turn {duplicate_of_turn}. Try a different entity or answer now.]"
        )

    if not docs:
        lines.append("[No relevant documents found.]")
    else:
        for i, doc in enumerate(docs, start=1):
            snippet = truncate_to_complete_sentences(doc.text, max_words=max_doc_words)
            seen_marker = " (already seen)" if normalize_title(doc.title) in seen_norm else ""
            lines.append(f"[Doc {i}] Title: {doc.title}{seen_marker}")
            lines.append(snippet)

    if searches_used is not None and max_search_calls is not None:
        remaining = max(0, max_search_calls - searches_used)
        if remaining == 0:
            lines.append(
                f"[Status: Search {searches_used}/{max_search_calls} used | 0 remaining. "
                f"Output your final <answer> now.]"
            )
        else:
            lines.append(
                f"[Status: Search {searches_used}/{max_search_calls} used | {remaining} remaining]"
            )

    lines.append("</information>")
    return "\n".join(lines)
