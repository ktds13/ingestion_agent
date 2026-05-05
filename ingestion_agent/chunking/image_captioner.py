"""
Image captioner for PDF image chunks.

Converts raw image bytes into a rich text description by calling an Azure OpenAI
vision-capable model (e.g. gpt-4o).  The caption is then used as the chunk's
embed_content so it flows through Enrich → Embed → Store unchanged.

Key design decisions
--------------------
* Async-first: `caption_images_async` accepts a list of image dicts and calls the
  vision LLM concurrently (bounded by settings.enrich_concurrency semaphore) to
  avoid serialising per-image round-trips.
* Graceful fallback: any single image that fails captioning (API error, content
  filter, corrupt bytes, etc.) gets a deterministic placeholder string so the
  pipeline never aborts.
* Sync wrapper: `caption_images` wraps the async function for callers that are
  not already inside an event loop (e.g. PDFChunkStrategy.build_tree).
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from loguru import logger
from openai import AsyncAzureOpenAI

from ingestion_agent.config import settings

# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are an expert document analyst. "
    "Your task is to describe embedded images found in PDF documents so they can be "
    "indexed and searched by downstream retrieval systems. "
    "Be factual, thorough, and precise. Never hallucinate content that is not visible."
)

_USER_PROMPT = (
    "Describe this image in detail for a search index. "
    "Include: visual content, any visible text or data, chart/table structure if present, "
    "colours, shapes, and any domain-specific elements (e.g. diagrams, logos, screenshots). "
    "Write in plain prose. Do not use bullet points. Maximum 3 paragraphs."
)

_FALLBACK_TEMPLATE = "[Image on page {page} (index {index}) — caption unavailable]"


# ── Core async captioner ───────────────────────────────────────────────────────


async def _caption_one(
    client: AsyncAzureOpenAI,
    semaphore: asyncio.Semaphore,
    image_dict: dict[str, Any],
) -> str:
    """
    Caption a single image dict.  Returns a fallback string on any error.

    image_dict keys:
        page  : int   — 1-based page number in the source PDF
        index : int   — 0-based image index within the page
        bytes : bytes — raw image bytes
        ext   : str   — file extension hint ("png", "jpeg", ...)
        bbox  : list  — bounding box (may be empty)
    """
    page: int = image_dict.get("page", 0)
    index: int = image_dict.get("index", 0)
    image_bytes: bytes = image_dict.get("bytes", b"")
    ext: str = image_dict.get("ext", "png")

    fallback = _FALLBACK_TEMPLATE.format(page=page, index=index)

    if not image_bytes:
        return fallback

    async with semaphore:
        try:
            b64_str = base64.b64encode(image_bytes).decode("utf-8")
            # Some models require "jpeg" rather than "jpg"
            mime_ext = "jpeg" if ext.lower() in ("jpg", "jpeg") else ext.lower()
            data_url = f"data:image/{mime_ext};base64,{b64_str}"

            messages_payload: list[Any] = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": "high"},
                        },
                        {"type": "text", "text": _USER_PROMPT},
                    ],
                },
            ]
            response = await client.chat.completions.create(
                model=settings.pdf_image_vision_deployment,
                messages=messages_payload,
                max_tokens=settings.pdf_image_caption_max_tokens,
                temperature=0.1,
            )

            caption: str = response.choices[0].message.content or ""
            caption = caption.strip()

            if not caption:
                logger.warning(f"[image_captioner] Empty caption for page={page} index={index}")
                return fallback

            logger.debug(
                f"[image_captioner] Captioned image page={page} index={index} "
                f"({len(caption)} chars)"
            )
            return caption

        except Exception as exc:
            logger.warning(
                f"[image_captioner] Failed to caption image page={page} index={index}: {exc}"
            )
            return fallback


# ── Public API ────────────────────────────────────────────────────────────────


async def caption_images_async(image_dicts: list[dict[str, Any]]) -> list[str]:
    """
    Caption a list of image dicts concurrently.

    Returns a list of caption strings in the same order as the input.
    Never raises — individual failures produce fallback strings.
    """
    if not image_dicts:
        return []

    client = AsyncAzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )
    semaphore = asyncio.Semaphore(settings.enrich_concurrency)

    try:
        tasks = [_caption_one(client, semaphore, img) for img in image_dicts]
        captions: list[str] = await asyncio.gather(*tasks)
        return list(captions)
    finally:
        await client.close()


def caption_images(image_dicts: list[dict[str, Any]]) -> list[str]:
    """
    Synchronous entry point — wraps caption_images_async.

    Safe to call from a non-async context (e.g. PDFChunkStrategy.build_tree).
    Uses asyncio.run() which creates a fresh event loop.
    """
    if not image_dicts:
        return []
    return asyncio.run(caption_images_async(image_dicts))
