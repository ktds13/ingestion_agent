"""
LRU-cached Azure OpenAI client singletons.

One AsyncAzureOpenAI and one instructor-patched client per process.
These are safe to share across async tasks because the openai SDK
uses httpx under the hood which is thread/task safe.
"""

from __future__ import annotations

from functools import lru_cache

import instructor
from openai import AsyncAzureOpenAI

from ingestion_agent.config import settings


@lru_cache(maxsize=1)
def get_openai_client() -> AsyncAzureOpenAI:
    """Cached raw Azure OpenAI async client."""
    return AsyncAzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


@lru_cache(maxsize=1)
def get_instructor_client() -> instructor.AsyncInstructor:
    """Cached instructor-patched client for structured LLM output."""
    raw = AsyncAzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )
    return instructor.from_openai(raw, mode=instructor.Mode.JSON)


def _rewrite_model() -> str:
    """Return the deployment name to use for query rewrite / rerank."""
    return settings.query_rewrite_model or settings.azure_openai_deployment_name


async def embed(text: str) -> list[float]:
    """Embed a single string using the configured Azure embedding deployment."""
    client = get_openai_client()
    resp = await client.embeddings.create(
        model=settings.azure_openai_embed_deployment,
        input=text,
    )
    return resp.data[0].embedding


async def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings in one API call (max ~2048 inputs)."""
    if not texts:
        return []
    client = get_openai_client()
    resp = await client.embeddings.create(
        model=settings.azure_openai_embed_deployment,
        input=texts,
    )
    # resp.data is ordered the same as `texts`
    return [item.embedding for item in sorted(resp.data, key=lambda x: x.index)]
