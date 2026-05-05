"""
Chat router — RAG-powered Q&A with Server-Sent Events streaming.

POST /chat
  Body: { "messages": [{"role": "user"|"assistant", "content": "..."}], "top_k": 8 }

SSE event sequence emitted per request:
  event: citations   data: [{index, source, level, breadcrumb, preview}]
  event: token       data: {"text": "..."}        (one per streamed delta)
  event: done        data: {}
  event: error       data: {"detail": "..."}

Retrieval pipeline per request:
  1. Embed last user message  → 1536-dim vector
  2. ANN cosine search        → top_k chunks from pgvector
  3. Pack context + citations → numbered [N] references
  4. Stream GPT completion    → token events
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, AsyncGenerator

import psycopg
import tiktoken
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from loguru import logger
from openai import AsyncAzureOpenAI
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from ingestion_agent.config import settings

router = APIRouter(tags=["chat"])

_enc = tiktoken.get_encoding("cl100k_base")


# ── Request / response models ─────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _trim_history(messages: list[ChatMessage], budget: int) -> list[ChatMessage]:
    """Keep the tail of the conversation that fits within `budget` tokens."""
    result: list[ChatMessage] = []
    used = 0
    for msg in reversed(messages):
        cost = _count_tokens(msg.content) + 4
        if used + cost > budget and result:
            break
        result.insert(0, msg)
        used += cost
    return result


def _breadcrumb(row: dict) -> str:
    """Build a human-readable breadcrumb from source_path + level."""
    name = Path(row.get("source_path", "unknown")).name
    level_label = {1: "Section", 2: "Paragraph", 3: "Sentence"}.get(row.get("level", 0), "Chunk")
    pos = row.get("position", 0)
    return f"{name} › {level_label} {pos + 1}"


# ── Retrieval ─────────────────────────────────────────────────────────────────


async def _embed(text: str) -> list[float]:
    """Embed a query string using the configured Azure OpenAI embedding model."""
    client = AsyncAzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )
    resp = await client.embeddings.create(
        model=settings.azure_openai_embed_deployment,
        input=text,
    )
    return resp.data[0].embedding


async def _retrieve(query_vec: list[float], top_k: int) -> list[dict]:
    """ANN cosine search against pgvector; returns rows ordered by similarity."""
    conn = await psycopg.AsyncConnection.connect(
        settings.database_url,
        row_factory=dict_row,
        autocommit=True,
    )
    await register_vector_async(conn)
    try:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    c.id,
                    c.content,
                    c.summary,
                    c.level,
                    c.position,
                    c.keywords,
                    d.source_path,
                    1 - (c.embedding <=> %s::vector) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (query_vec, query_vec, top_k),
            )
            rows = await cur.fetchall()
    finally:
        await conn.close()
    return list(rows)


def _pack_context(chunks: list[dict], max_tokens: int = 3000) -> tuple[str, list[dict]]:
    """
    Pack chunks into a numbered context string within `max_tokens`.
    Returns (packed_text, citations_list).
    """
    lines: list[str] = []
    citations: list[dict] = []
    used = 0

    for i, row in enumerate(chunks, start=1):
        content = (row.get("summary") or row.get("content") or "").strip()
        if not content:
            continue
        block = f"[{i}] {content}"
        cost = _count_tokens(block)
        if used + cost > max_tokens and citations:
            break
        lines.append(block)
        used += cost
        citations.append(
            {
                "index": i,
                "source": Path(row.get("source_path", "")).name,
                "source_path": row.get("source_path", ""),
                "level": row.get("level", 0),
                "breadcrumb": _breadcrumb(row),
                "score": round(row.get("score", 0.0), 3),
                "preview": content[:200],
            }
        )

    return "\n\n".join(lines), citations


# ── SSE generator ─────────────────────────────────────────────────────────────


async def _stream(req: ChatRequest) -> AsyncGenerator[str, None]:
    try:
        # 1. Extract last user message
        user_msgs = [m for m in req.messages if m.role == "user"]
        if not user_msgs:
            yield _sse("error", {"detail": "No user message found."})
            return
        query_text = user_msgs[-1].content

        # 2. Embed + retrieve
        try:
            query_vec = await _embed(query_text)
            chunks = await _retrieve(query_vec, req.top_k)
        except Exception as exc:
            logger.exception("[chat] retrieval failed")
            yield _sse("error", {"detail": f"Retrieval failed: {exc}"})
            return

        # 3. Pack context
        if not chunks:
            context_text = ""
            citations: list[dict] = []
        else:
            context_text, citations = _pack_context(chunks, max_tokens=settings.chat_context_tokens)

        # 4. Emit citations before first token
        yield _sse("citations", citations)

        # 5. Build message list for the LLM
        system_ctx = settings.chat_system_prompt + (
            f"\n\nUse ONLY the context below to answer. "
            f"Cite sources with [N] numbers.\n\n{context_text}"
            if context_text
            else "\n\nNo documents have been ingested yet. Tell the user to upload documents first."
        )
        history = _trim_history(req.messages[:-1], settings.chat_history_max_tokens)
        oai_messages: list[dict[str, str]] = [{"role": "system", "content": system_ctx}]
        for m in history:
            oai_messages.append({"role": m.role, "content": m.content})
        oai_messages.append({"role": "user", "content": query_text})

        # 6. Stream GPT completion
        client = AsyncAzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        async with await client.chat.completions.create(
            model=settings.azure_openai_deployment_name,
            messages=oai_messages,  # type: ignore[arg-type]
            stream=True,
        ) as stream:
            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield _sse("token", {"text": delta.content})

        yield _sse("done", {})

    except Exception as exc:
        logger.exception("[chat] stream error")
        yield _sse("error", {"detail": str(exc)})


# ── Endpoint ──────────────────────────────────────────────────────────────────


@router.post("/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    """RAG chat — retrieves relevant chunks then streams a GPT answer via SSE."""
    return StreamingResponse(
        _stream(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
