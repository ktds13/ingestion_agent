"""
Stage 2 — Retriever

Hybrid retrieval with Reciprocal Rank Fusion (RRF) and hierarchical auto-merge.

Steps:
  1. Concurrent vector searches: main query + HyDE + sub-questions
  2. Concurrent keyword/FTS search (if hybrid enabled)
  3. RRF fusion of all ranked lists into a single scored list
  4. Hierarchical auto-merge (L3 → L2 when threshold siblings share a parent)
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from loguru import logger

from ingestion_agent.config import settings
from ingestion_agent.query.adapters.docstore import auto_merge
from ingestion_agent.query.adapters.vector_store import keyword_search, vector_search
from ingestion_agent.query.models import ChunkHit, ProcessedQuery, RawHits

# RRF constant (rank offset) — standard value from the original RRF paper
_RRF_K = 60


# ── Reciprocal Rank Fusion ─────────────────────────────────────────────────────


def _rrf_fuse(
    ranked_lists: list[list[ChunkHit]],
    weights: list[float],
    top_k: int,
) -> list[ChunkHit]:
    """
    Merge multiple ranked hit lists using Reciprocal Rank Fusion.

    score(doc) = Σ  weight_i / (k + rank_i(doc))

    Returns the top-k hits sorted by fused score descending.
    """
    scores: dict[str, float] = defaultdict(float)
    hits_by_id: dict[str, ChunkHit] = {}

    for ranked_list, weight in zip(ranked_lists, weights):
        for rank, hit in enumerate(ranked_list, start=1):
            scores[hit.chunk_id] += weight / (_RRF_K + rank)
            if hit.chunk_id not in hits_by_id:
                hits_by_id[hit.chunk_id] = hit

    # Normalise scores to [0, 1] so downstream cutoffs (designed for cosine
    # similarity) remain meaningful.  The raw RRF values are tiny (≤ ~0.05),
    # which would cause every hit to be dropped by a 0.20 cutoff.
    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)[:top_k]
    max_score = scores[sorted_ids[0]] if sorted_ids else 1.0
    return [
        ChunkHit(**{**hits_by_id[cid].model_dump(), "score": scores[cid] / max_score})
        for cid in sorted_ids
    ]


# ── Main stage function ────────────────────────────────────────────────────────


async def retrieve(processed: ProcessedQuery) -> RawHits:
    """
    Runs all vector and keyword searches concurrently, fuses results via RRF,
    applies hierarchical auto-merge, and returns a RawHits bundle.
    """
    top_k = processed.top_k
    filters = processed.filters
    ef = settings.query_hnsw_ef_search

    # Build all async search tasks
    vector_tasks: list[asyncio.Task[list[ChunkHit]]] = []
    vector_weights: list[float] = []

    # Main query vector search
    vector_tasks.append(
        asyncio.create_task(vector_search(processed.query_embedding, top_k, filters, ef))
    )
    vector_weights.append(1.0)

    # HyDE vector search
    if processed.hyde_embedding:
        vector_tasks.append(
            asyncio.create_task(vector_search(processed.hyde_embedding, top_k, filters, ef))
        )
        vector_weights.append(0.8)  # slightly lower weight than main query

    # Sub-question vector searches
    for sub_emb in processed.sub_embeddings:
        vector_tasks.append(asyncio.create_task(vector_search(sub_emb, top_k, filters, ef)))
        vector_weights.append(0.6)

    # Keyword/FTS search
    keyword_task: asyncio.Task[list[ChunkHit]] | None = None
    if settings.query_use_hybrid and processed.keywords:
        keyword_task = asyncio.create_task(keyword_search(processed.keywords, top_k, filters))

    # Await all search tasks
    vector_results = await asyncio.gather(*vector_tasks)
    keyword_results: list[ChunkHit] = await keyword_task if keyword_task else []

    logger.debug(
        "[query.retrieve] vector_lists={} keyword_hits={} top_k={}",
        len(vector_results),
        len(keyword_results),
        top_k,
    )

    # Build ranked lists and weights for RRF
    all_lists: list[list[ChunkHit]] = list(vector_results)
    all_weights: list[float] = list(vector_weights)

    if keyword_results:
        all_lists.append(keyword_results)
        all_weights.append(settings.query_keyword_weight)

    if not any(all_lists):
        return RawHits(
            hits=[],
            rewritten_text=processed.rewritten_text,
            keywords=processed.keywords,
            max_context_tokens=processed.max_context_tokens,
            conversation_history=processed.conversation_history,
        )

    # RRF fusion
    fused = _rrf_fuse(all_lists, all_weights, top_k * 2)  # fetch extra for post-proc

    # Hierarchical auto-merge
    merged = await auto_merge(fused, settings.query_merge_threshold)

    logger.debug(
        "[query.retrieve] fused={} after_merge={}",
        len(fused),
        len(merged),
    )

    return RawHits(
        hits=merged,
        rewritten_text=processed.rewritten_text,
        keywords=processed.keywords,
        max_context_tokens=processed.max_context_tokens,
        conversation_history=processed.conversation_history,
    )
