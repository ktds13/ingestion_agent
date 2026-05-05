"""
Stage 3 — PostProcessing

Refines the raw hit list from the Retriever:
  1. Apply similarity score cutoff (drop low-relevance hits)
  2. Deduplicate by parent path (prefer higher-level chunks over children)
  3. LLM reranking via instructor — concurrently scores each hit vs. the query
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, Field

from ingestion_agent.config import settings
from ingestion_agent.query.adapters.llm import _rewrite_model, get_instructor_client
from ingestion_agent.query.models import ChunkHit, RankedHits, RawHits


# ── LLM rerank structured output ──────────────────────────────────────────────


class _RerankScore(BaseModel):
    relevance: int = Field(
        ge=0,
        le=10,
        description="Relevance score 0-10 (10 = perfectly answers the query)",
    )
    reason: str = Field(description="One-sentence justification")


async def _score_chunk(
    query: str, hit: ChunkHit, semaphore: asyncio.Semaphore
) -> tuple[ChunkHit, int]:
    """Score a single chunk against the query using an LLM."""
    async with semaphore:
        text = (hit.summary or hit.content)[:500]
        try:
            client = get_instructor_client()
            result: _RerankScore = await client.chat.completions.create(
                model=_rewrite_model(),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Rate how relevant the following document excerpt is "
                            "to the query. Score from 0 (irrelevant) to 10 (perfect match)."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Query: {query}\n\nExcerpt: {text}",
                    },
                ],
                response_model=_RerankScore,
            )
            return hit, result.relevance
        except Exception:
            # On LLM error, fall back to the RRF score as a proxy
            return hit, int(hit.score * 10)


# ── Main stage function ────────────────────────────────────────────────────────


async def postprocess(raw: RawHits) -> RankedHits:
    """
    1. Score cutoff
    2. Dedup by parent/source path
    3. LLM rerank top-N candidates
    """
    hits = list(raw.hits)

    # ── 1. Score cutoff ───────────────────────────────────────────────────────
    before = len(hits)
    hits = [h for h in hits if h.score >= settings.query_score_cutoff]
    logger.debug(
        "[query.postprocess] cutoff={} removed={} remaining={}",
        settings.query_score_cutoff,
        before - len(hits),
        len(hits),
    )

    if not hits:
        return RankedHits(
            hits=[],
            rewritten_text=raw.rewritten_text,
            keywords=raw.keywords,
            max_context_tokens=raw.max_context_tokens,
            conversation_history=raw.conversation_history,
        )

    # ── 2. Dedup by parent path (prefer L1 > L2 > L3 for same document section) ─
    seen_parents: set[str] = set()
    deduped: list[ChunkHit] = []
    for hit in hits:
        # Key: source_path + parent_id (or chunk_id if no parent)
        key = f"{hit.source_path}:{hit.parent_id or hit.chunk_id}"
        if key not in seen_parents:
            seen_parents.add(key)
            deduped.append(hit)

    # Take the top candidates for reranking (saves LLM cost)
    candidates = deduped[: settings.query_rerank_top_n * 2]

    # ── 3. LLM rerank ────────────────────────────────────────────────────────
    semaphore = asyncio.Semaphore(settings.query_rerank_concurrency)
    scored = await asyncio.gather(
        *[_score_chunk(raw.rewritten_text, hit, semaphore) for hit in candidates]
    )

    # Sort by LLM relevance score (desc), then by original RRF score as tiebreaker
    ranked = sorted(scored, key=lambda x: (x[1], x[0].score), reverse=True)
    final_hits = [hit for hit, _ in ranked[: settings.query_rerank_top_n]]

    logger.debug(
        "[query.postprocess] deduped={} reranked={} final={}",
        len(deduped),
        len(candidates),
        len(final_hits),
    )

    return RankedHits(
        hits=final_hits,
        rewritten_text=raw.rewritten_text,
        keywords=raw.keywords,
        max_context_tokens=raw.max_context_tokens,
        conversation_history=raw.conversation_history,
    )
