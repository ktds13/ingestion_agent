"""
Query / Chat v2 router — LlamaIndex Workflow-backed RAG with SSE streaming.

POST /query
  Body: {
    "messages": [{"role": "user"|"assistant", "content": "..."}],
    "top_k": 20,
    "filters": {"input_type": "pdf"},
    "max_context_tokens": 6000
  }

SSE event sequence:
  event: citations   data: [{index, source, level, breadcrumb, score, preview}]
  event: token       data: {"text": "..."}   (one per streamed GPT delta)
  event: done        data: {}
  event: error       data: {"detail": "..."}
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from typing import Any, AsyncGenerator, Optional

import tiktoken
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

from ingestion_agent.config import settings
from ingestion_agent.query.adapters.llm import get_openai_client
from ingestion_agent.query.engine import QueryEngine
from ingestion_agent.query.models import RetrievalFilters, UserQuery

router = APIRouter(tags=["chat"])

_enc = tiktoken.get_encoding("cl100k_base")


# ── Singleton engine ───────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _engine() -> QueryEngine:
    return QueryEngine(timeout=120.0)


# ── Request / Response models ──────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class FilterParams(BaseModel):
    input_type: Optional[str] = None
    source_path: Optional[str] = None


class QueryRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    top_k: int = Field(default=20, ge=1, le=100)
    filters: Optional[FilterParams] = None
    max_context_tokens: int = Field(default=6000, ge=500, le=16000)


# ── Helpers ────────────────────────────────────────────────────────────────────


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


# ── SSE streaming generator ────────────────────────────────────────────────────


async def _stream(req: QueryRequest) -> AsyncGenerator[str, None]:
    try:
        # 1. Extract last user message
        user_msgs = [m for m in req.messages if m.role == "user"]
        if not user_msgs:
            yield _sse("error", {"detail": "No user message found."})
            return
        query_text = user_msgs[-1].content

        # 2. Build conversation history (exclude the last user message — it's the query)
        history = _trim_history(req.messages[:-1], settings.chat_history_max_tokens)

        # 3. Run LlamaIndex Workflow to get ContextBundle
        filters = (
            RetrievalFilters(
                input_type=req.filters.input_type,
                source_path=req.filters.source_path,
            )
            if req.filters
            else None
        )
        user_query = UserQuery(
            text=query_text,
            top_k=req.top_k,
            filters=filters,
            max_context_tokens=req.max_context_tokens,
            conversation_history=[m.model_dump() for m in history],
        )

        try:
            bundle = await _engine().aquery(user_query)
        except Exception as exc:
            logger.exception("[query.router] workflow failed")
            yield _sse("error", {"detail": f"Retrieval pipeline failed: {exc}"})
            return

        # 4. Emit citations before the first token
        yield _sse(
            "citations",
            [c.model_dump() for c in bundle.citations],
        )

        # 5. Build LLM prompt
        if bundle.packed_text:
            context_block = (
                "\n\nUse ONLY the numbered context below to answer. "
                "Cite sources with [N] numbers.\n\n" + bundle.packed_text
            )
        else:
            context_block = (
                "\n\nNo relevant documents were found. Tell the user to upload documents first."
            )

        system_content = settings.chat_system_prompt + context_block

        oai_messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        for m in history:
            oai_messages.append({"role": m.role, "content": m.content})
        oai_messages.append({"role": "user", "content": query_text})

        # 6. Stream GPT completion
        client = get_openai_client()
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
        logger.exception("[query.router] stream error")
        yield _sse("error", {"detail": str(exc)})


# ── Endpoint ───────────────────────────────────────────────────────────────────


@router.post("/query")
async def query_chat(req: QueryRequest) -> StreamingResponse:
    """
    LlamaIndex Workflow-backed RAG chat.
    Runs 4-stage pipeline (rewrite → retrieve → rerank → pack) then streams GPT answer via SSE.
    """
    return StreamingResponse(
        _stream(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
