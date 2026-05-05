"""
Stage 1 — QueryProcessing

Transforms a raw UserQuery into a ProcessedQuery by:
  1. Rewriting the query for better retrieval (LLM)
  2. Extracting search keywords (LLM, structured output via instructor)
  3. Optionally decomposing into ≤3 sub-questions (LLM)
  4. Optionally generating a HyDE document (LLM) and embedding it
  5. Embedding the rewritten query (and all sub-questions)
"""

from __future__ import annotations

import asyncio

from loguru import logger
from pydantic import BaseModel, Field

from ingestion_agent.config import settings
from ingestion_agent.query.adapters.llm import (
    _rewrite_model,
    embed,
    embed_batch,
    get_instructor_client,
    get_openai_client,
)
from ingestion_agent.query.models import ProcessedQuery, UserQuery


# ── Structured output schemas ─────────────────────────────────────────────────


class _RewriteOutput(BaseModel):
    rewritten_query: str = Field(description="Search-optimised version of the user question")
    keywords: list[str] = Field(
        description="3-10 important keywords and phrases for BM25 search",
        max_length=10,
    )


class _DecompositionOutput(BaseModel):
    sub_questions: list[str] = Field(
        description="Up to 3 specific sub-questions that together cover the original query",
        max_length=3,
    )


# ── Rewrite + keyword extraction ───────────────────────────────────────────────


async def _rewrite_and_extract_keywords(text: str) -> _RewriteOutput:
    client = get_instructor_client()
    return await client.chat.completions.create(
        model=_rewrite_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a retrieval expert. Rewrite the user question to be "
                    "clearer and more specific for document retrieval. "
                    "Also extract the most important keywords."
                ),
            },
            {"role": "user", "content": text},
        ],
        response_model=_RewriteOutput,
    )


# ── Decomposition ──────────────────────────────────────────────────────────────


async def _decompose(text: str) -> list[str]:
    client = get_instructor_client()
    result: _DecompositionOutput = await client.chat.completions.create(
        model=_rewrite_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "Decompose the user question into at most 3 specific, "
                    "non-overlapping sub-questions that together answer the original. "
                    "If the question is already simple, return just one sub-question."
                ),
            },
            {"role": "user", "content": text},
        ],
        response_model=_DecompositionOutput,
    )
    return result.sub_questions


# ── HyDE ───────────────────────────────────────────────────────────────────────


async def _generate_hyde(text: str) -> str:
    """Generate a hypothetical answer document to improve embedding alignment."""
    client = get_openai_client()
    resp = await client.chat.completions.create(
        model=_rewrite_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a concise hypothetical document (2-3 sentences) that "
                    "would directly answer the following question. "
                    "Be factual and use domain-specific language."
                ),
            },
            {"role": "user", "content": text},
        ],
        max_tokens=200,
    )
    return resp.choices[0].message.content or text


# ── Main stage function ────────────────────────────────────────────────────────


async def process_query(query: UserQuery) -> ProcessedQuery:
    """
    Orchestrates LLM rewrite, keyword extraction, optional decomposition + HyDE,
    and batch embedding. Returns a fully enriched ProcessedQuery.
    """
    logger.debug("[query.process] rewriting query: {!r}", query.text[:80])

    # 1. Rewrite + keyword extraction (always)
    rewrite_task = asyncio.create_task(_rewrite_and_extract_keywords(query.text))

    # 2. Optional HyDE — start concurrently
    hyde_task = (
        asyncio.create_task(_generate_hyde(query.text)) if settings.query_enable_hyde else None
    )

    # 3. Optional decomposition — start concurrently
    decompose_task = (
        asyncio.create_task(_decompose(query.text)) if settings.query_enable_decomposition else None
    )

    # Await all tasks
    rewrite_out: _RewriteOutput = await rewrite_task
    hyde_text: str | None = await hyde_task if hyde_task else None
    sub_questions: list[str] = await decompose_task if decompose_task else []

    logger.debug(
        "[query.process] rewritten={!r} keywords={} subs={} hyde={}",
        rewrite_out.rewritten_query[:60],
        rewrite_out.keywords,
        len(sub_questions),
        hyde_text is not None,
    )

    # 4. Batch embed: rewritten + HyDE + sub-questions
    texts_to_embed: list[str] = [rewrite_out.rewritten_query]
    if hyde_text:
        texts_to_embed.append(hyde_text)
    for sq in sub_questions:
        texts_to_embed.append(sq)

    embeddings = await embed_batch(texts_to_embed)

    idx = 0
    query_embedding = embeddings[idx]
    idx += 1

    hyde_embedding: list[float] | None = None
    if hyde_text:
        hyde_embedding = embeddings[idx]
        idx += 1

    sub_embeddings: list[list[float]] = []
    for _ in sub_questions:
        sub_embeddings.append(embeddings[idx])
        idx += 1

    return ProcessedQuery(
        original_text=query.text,
        rewritten_text=rewrite_out.rewritten_query,
        keywords=rewrite_out.keywords,
        sub_questions=sub_questions,
        query_embedding=query_embedding,
        hyde_embedding=hyde_embedding,
        sub_embeddings=sub_embeddings,
        top_k=query.top_k,
        filters=query.filters,
        max_context_tokens=query.max_context_tokens,
        conversation_history=query.conversation_history,
    )
