"""Hybrid search over a filing's sections.

BM25 always runs. When an embedding model is available (the optional
`vector` extra installs fastembed), dense cosine similarity runs too and the
two rankings are merged with reciprocal rank fusion (RRF).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .sections import Section

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "we our us".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Chunk:
    item: str
    title: str
    index: int
    text: str


def chunk_sections(sections: dict[str, Section], max_chars: int = 1500) -> list[Chunk]:
    """Pack each section's paragraphs into chunks of about `max_chars`.

    Chunks never cross a section boundary, and each one carries its item so a
    search hit can be cited back to "Item 1A".
    """
    chunks: list[Chunk] = []
    for sec in sections.values():
        buf: list[str] = []
        size = 0
        n = 0
        for para in sec.text.split("\n"):
            if size + len(para) > max_chars and buf:
                chunks.append(Chunk(sec.item, sec.title, n, "\n".join(buf)))
                n += 1
                buf, size = [], 0
            pieces = _split_long(para, max_chars)
            for piece in pieces[:-1]:  # a long paragraph becomes chunks of its own
                chunks.append(Chunk(sec.item, sec.title, n, piece))
                n += 1
            buf.append(pieces[-1])
            size += len(pieces[-1])
        if buf:
            chunks.append(Chunk(sec.item, sec.title, n, "\n".join(buf)))
    return chunks


_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


def _split_long(para: str, max_chars: int) -> list[str]:
    """Split a paragraph into pieces of at most `max_chars`, at sentence ends when possible."""
    if len(para) <= max_chars:
        return [para]
    pieces: list[str] = []
    cur = ""
    for sent in _SENTENCE_END.split(para):
        while len(sent) > max_chars:  # no sentence end in sight (a flattened table)
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sent[:max_chars])
            sent = sent[max_chars:]
        if cur and len(cur) + 1 + len(sent) > max_chars:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}" if cur else sent
    if cur:
        pieces.append(cur)
    return pieces


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len, strict=True):
            s = 0.0
            for t in query:
                f = tf.get(t)
                if not f:
                    continue
                s += (
                    self.idf[t]
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
                )
            out.append(s)
        return out


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Local embeddings with fastembed (ONNX, CPU, no API key)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # optional dependency

        self._model = TextEmbedding(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]


def default_embedder() -> Embedder | None:
    try:
        return FastEmbedder()
    except ImportError:
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _ranks(scores: list[float]) -> list[int]:
    """Rank position (0 = best) of each document."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [0] * len(scores)
    for pos, i in enumerate(order):
        ranks[i] = pos
    return ranks


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int
    dense_rank: int | None


class SectionIndex:
    """Search index over one filing. Build once, query many times."""

    RRF_K = 60

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.title + " " + c.text) for c in chunks])
        self.embedder = embedder
        # Embedding a 10-K takes seconds on CPU, so it waits for the first search.
        self._vectors: list[list[float]] | None = None

    @property
    def mode(self) -> str:
        return "hybrid (BM25 + dense, RRF)" if self.embedder is not None else "BM25"

    def _dense_vectors(self) -> list[list[float]] | None:
        if self.embedder is None:
            return None
        if self._vectors is None:
            self._vectors = self.embedder.embed([c.text for c in self.chunks])
        return self._vectors

    def search(self, query: str, k: int = 5, items: set[str] | None = None) -> list[Hit]:
        if not self.chunks:
            return []
        bm = self.bm25.scores(tokenize(query))
        bm_rank = _ranks(bm)
        dense_rank: list[int] | None = None
        vectors = self._dense_vectors()
        if vectors is not None and self.embedder is not None:
            qv = self.embedder.embed([query])[0]
            dense_rank = _ranks([_cosine(qv, v) for v in vectors])

        hits = []
        for i, c in enumerate(self.chunks):
            if items and c.item not in items:
                continue
            if dense_rank is None:
                if bm[i] <= 0:
                    continue
                score = bm[i]
            else:
                # A chunk with no keyword match gets no BM25 vote; its rank
                # among zero scores would only reflect document order.
                lexical = 1 / (self.RRF_K + bm_rank[i] + 1) if bm[i] > 0 else 0.0
                score = lexical + 1 / (self.RRF_K + dense_rank[i] + 1)
            hits.append(Hit(c, score, bm_rank[i], dense_rank[i] if dense_rank else None))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]
