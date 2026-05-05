"""
Stage 6 — Embed

Responsibilities:
- Embed each chunk's embed_content using Azure OpenAI text-embedding-3-small
- Batch calls to stay within API rate limits (configurable batch size)
- Retry with exponential backoff on transient errors (tenacity)
- All three levels (L1, L2, L3) are embedded
- embed_content = overlap_prefix + content — provides full context to the model

Output: EmbeddedChunkTree — all chunks with embedding: list[float] populated.
"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger
from openai import AsyncAzureOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ingestion_agent.config import settings
from ingestion_agent.pipeline.models import (
    EmbeddedChunk,
    EmbeddedChunkTree,
    EnrichedChunk,
    EnrichedChunkTree,
)

# ── Azure OpenAI client ───────────────────────────────────────────────────────


def _make_embed_client() -> AsyncAzureOpenAI:
    return AsyncAzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


# ── Retry-decorated batch embed ───────────────────────────────────────────────


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(settings.embed_max_retries),
    wait=wait_exponential(multiplier=settings.embed_retry_wait_seconds, min=1, max=30),
    reraise=True,
)
async def _embed_batch(client: AsyncAzureOpenAI, texts: list[str]) -> list[list[float]]:
    response = await client.embeddings.create(
        model=settings.azure_openai_embed_deployment,
        input=texts,
    )
    # Response items are ordered by index
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


# ── Main async pipeline ───────────────────────────────────────────────────────


async def _run_async(tree: EnrichedChunkTree) -> EmbeddedChunkTree:
    client = _make_embed_client()
    chunks = tree.chunks
    batch_size = settings.embed_batch_size

    embeddings: list[list[float]] = []

    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start : batch_start + batch_size]
        texts = [c.embed_content for c in batch]

        logger.debug(
            f"[embed] Batch {batch_start // batch_size + 1} | "
            f"chunks {batch_start}–{batch_start + len(batch) - 1}"
        )

        try:
            batch_embeddings = await _embed_batch(client, texts)
            embeddings.extend(batch_embeddings)
        except Exception as exc:
            logger.error(f"[embed] Batch failed permanently after retries: {exc}")
            # Fill with empty embeddings for failed batch — pipeline continues
            embeddings.extend([[] for _ in batch])

    embedded_chunks = [
        EmbeddedChunk.from_enriched(chunk, embedding)
        for chunk, embedding in zip(chunks, embeddings)
    ]

    logger.info(f"[embed] {tree.source_path.name!r} | {len(embedded_chunks)} chunks embedded")

    await client.close()

    return EmbeddedChunkTree(
        document_id=tree.document_id,
        source_path=tree.source_path,
        input_type=tree.input_type,
        chunks=embedded_chunks,
    )


def run(tree: EnrichedChunkTree) -> EmbeddedChunkTree:
    """Synchronous entry point."""
    return asyncio.run(_run_async(tree))
