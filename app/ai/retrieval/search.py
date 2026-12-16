from __future__ import annotations

from typing import Awaitable, Callable

from app.ai.llm import EmbeddingResult, embed as default_embed

from .fusion import reciprocal_rank_fusion
from .repository import ChunkSearchRepository
from .types import RetrievedChunk, SearchMode

EmbedFn = Callable[..., Awaitable[EmbeddingResult]]


async def retrieve(
    query: str,
    *,
    org_id: str,
    course_id: str,
    repo: ChunkSearchRepository,
    mode: SearchMode = SearchMode.HYBRID,
    candidates_per_search: int = 20,   # RETRIEVE_TOP_K in the guide
    final_top_n: int = 5,              # CONTEXT_TOP_N in the guide
    min_score: float = 0.0,            # tune with the evaluation harness, not by guessing
    embed_fn: EmbedFn | None = None,   # injectable for tests; defaults to the real llm.embed
) -> list[RetrievedChunk]:
    """
    Find the chunks most relevant to `query`, inside one course only.

    Steps (matching the AI Team Guide's hybrid retrieval table):
      1. Keyword search, top N candidates
      2. Semantic search, top N candidates (the query is embedded with the SAME
         model the chunks were embedded with)
      3. Fuse the two rankings with Reciprocal Rank Fusion
      4. Keep the top final_top_n, dropping anything below min_score
    """
    embed_fn = embed_fn or default_embed

    if mode == SearchMode.KEYWORD:
        ranked = await repo.keyword_search(
            query, org_id=org_id, course_id=course_id, limit=candidates_per_search
        )
        return _finish(ranked, final_top_n, min_score)

    query_vector = (
        await embed_fn([query], caller="retrieval", org_id=org_id)
    ).vectors[0]

    if mode == SearchMode.DENSE:
        ranked = await repo.vector_search(
            query_vector, org_id=org_id, course_id=course_id, limit=candidates_per_search
        )
        return _finish(ranked, final_top_n, min_score)

    # HYBRID
    keyword_hits = await repo.keyword_search(
        query, org_id=org_id, course_id=course_id, limit=candidates_per_search
    )
    vector_hits = await repo.vector_search(
        query_vector, org_id=org_id, course_id=course_id, limit=candidates_per_search
    )

    fused = reciprocal_rank_fusion(
        [[c.chunk_id for c in keyword_hits], [c.chunk_id for c in vector_hits]]
    )

    by_id = {c.chunk_id: c for c in keyword_hits + vector_hits}
    ordered_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)
    merged = [by_id[cid].model_copy(update={"score": fused[cid]}) for cid in ordered_ids]

    return _finish(merged, final_top_n, min_score)


def _finish(ranked: list[RetrievedChunk], top_n: int, min_score: float) -> list[RetrievedChunk]:
    return [c for c in ranked if c.score >= min_score][:top_n]
