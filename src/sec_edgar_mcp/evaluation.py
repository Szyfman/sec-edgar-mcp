"""Retrieval evaluation: labeled questions, relevance and ranking metrics.

A question names a filing, the Items that answer it and one or more phrases.
A chunk is relevant when it sits in one of those Items and contains every phrase
(case-insensitive). Labels stay checkable by anyone with the filing, and no
LLM judge is involved.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .search import Chunk


@dataclass(frozen=True)
class Question:
    id: str
    ticker: str
    accession_number: str
    items: tuple[str, ...]  # Items whose text answers the question
    type: str  # "lexical" (uses the filing's words) or "paraphrase" (avoids them)
    query: str
    must_contain: tuple[str, ...] = field(default_factory=tuple)


def load_questions(path: str | Path) -> list[Question]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            d["must_contain"] = tuple(d["must_contain"])
            d["items"] = tuple(d["items"])
            out.append(Question(**d))
    return out


def is_relevant(chunk: Chunk, q: Question) -> bool:
    if chunk.item not in q.items:
        return False
    text = chunk.text.lower()
    return all(p.lower() in text for p in q.must_contain)


def first_relevant_rank(ranked: Sequence[Chunk], q: Question) -> int | None:
    """1-based rank of the first relevant chunk, or None."""
    for i, c in enumerate(ranked, 1):
        if is_relevant(c, q):
            return i
    return None


@dataclass
class Scores:
    n: int
    hit_at_1: float
    hit_at_5: float
    mrr_at_10: float
    item_at_1: float  # top hit comes from an expected Item

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "hit@1": round(self.hit_at_1, 3),
            "hit@5": round(self.hit_at_5, 3),
            "mrr@10": round(self.mrr_at_10, 3),
            "item@1": round(self.item_at_1, 3),
        }


def score(results: Iterable[tuple[int | None, str | None, tuple[str, ...]]]) -> Scores:
    """Aggregate (first relevant rank, item of the top hit, expected items) triples."""
    rows = list(results)
    n = len(rows)
    if not n:
        return Scores(0, 0.0, 0.0, 0.0, 0.0)
    h1 = sum(1 for r, _, _ in rows if r == 1)
    h5 = sum(1 for r, _, _ in rows if r is not None and r <= 5)
    mrr = sum(1 / r for r, _, _ in rows if r is not None and r <= 10)
    item1 = sum(1 for _, top, want in rows if top in want)
    return Scores(n, h1 / n, h5 / n, mrr / n, item1 / n)
