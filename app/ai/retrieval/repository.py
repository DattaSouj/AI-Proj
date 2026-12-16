from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Protocol

from app.ai.ingestion import EmbeddedChunk

from .types import RetrievedChunk


class ChunkSearchRepository(Protocol):
    """
    What retrieval needs from the database. Both methods take org_id and
    course_id as REQUIRED arguments on purpose: the guide says skipping that
    filter is a data leak, so the signature makes it impossible to forget.

    Both methods return results ranked best-first.
    """

    async def keyword_search(
        self, query: str, *, org_id: str, course_id: str, limit: int
    ) -> list[RetrievedChunk]:
        ...

    async def vector_search(
        self, query_vector: list[float], *, org_id: str, course_id: str, limit: int
    ) -> list[RetrievedChunk]:
        ...


# --- Fake implementation, for local testing only ---------------------------
# Not for production. The real version runs full-text search (ts_rank) and
# pgvector cosine distance (<=>) in Postgres. This one does the same jobs
# in plain Python so the retrieval logic can be tested now.


_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


@dataclass
class _StoredChunk:
    chunk_id: int
    org_id: str
    course_id: str
    document_id: str
    page_number: int
    text: str
    embedding: list[float]


@dataclass
class FakeChunkSearchRepository:
    chunks: list[_StoredChunk] = field(default_factory=list)

    def load(self, embedded: list[EmbeddedChunk], *, org_id: str, course_id: str) -> None:
        """Test helper: load EmbeddedChunks (as produced by the ingestion pipeline)
        into the fake, assigning IDs the way a database sequence would."""
        for chunk in embedded:
            self.chunks.append(
                _StoredChunk(
                    chunk_id=len(self.chunks) + 1,
                    org_id=org_id,
                    course_id=course_id,
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    embedding=chunk.embedding,
                )
            )

    def _scoped(self, org_id: str, course_id: str) -> list[_StoredChunk]:
        # The isolation rule lives here, in the one place every search goes through.
        return [c for c in self.chunks if c.org_id == org_id and c.course_id == course_id]

    async def keyword_search(
        self, query: str, *, org_id: str, course_id: str, limit: int
    ) -> list[RetrievedChunk]:
        query_words = _words(query)
        scored = []
        for c in self._scoped(org_id, course_id):
            overlap = len(query_words & _words(c.text))
            if overlap > 0:
                scored.append((overlap, c))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_to_result(c, float(score)) for score, c in scored[:limit]]

    async def vector_search(
        self, query_vector: list[float], *, org_id: str, course_id: str, limit: int
    ) -> list[RetrievedChunk]:
        scored = [
            (_cosine(query_vector, c.embedding), c)
            for c in self._scoped(org_id, course_id)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_to_result(c, score) for score, c in scored[:limit]]


def _to_result(c: _StoredChunk, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=c.chunk_id,
        document_id=c.document_id,
        page_number=c.page_number,
        text=c.text,
        score=score,
    )
