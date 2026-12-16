"""
Reciprocal Rank Fusion (RRF).

Keyword search and semantic search produce two different rankings with
two different score scales (BM25-style keyword scores vs cosine
similarity). You can't add those numbers together meaningfully. RRF
sidesteps that by ignoring the raw scores entirely and only using each
chunk's *position* in each list:

    fused_score(chunk) = sum over lists of 1 / (k + rank)

A chunk ranked 1st in both lists scores highest. A chunk ranked 1st in
one list and absent from the other still gets a decent score. k=60 is
the standard constant from the original RRF paper and the value the
AI Team Guide specifies.
"""
from __future__ import annotations

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    *,
    k: int = RRF_K,
) -> dict[int, float]:
    """
    ranked_lists: each inner list is chunk IDs, best first.
    Returns a map of chunk_id -> fused score (higher is better).
    """
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, chunk_id in enumerate(ranking, start=1):  # rank starts at 1, per the formula
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores
