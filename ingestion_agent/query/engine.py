"""
RAG Query Engine implemented as a LlamaIndex Workflow.

Architecture (event-driven, stage-to-stage via typed Events):

    QueryStartEvent
        ↓ [process_query_step]
    ProcessedQueryEvent
        ↓ [retrieve_step]
    RawHitsEvent
        ↓ [postprocess_step]
    RankedHitsEvent
        ↓ [select_context_step]
    StopEvent(result=ContextBundle)

Best practices followed:
  - Each step has ONE input event type and ONE output event type
  - Frozen Pydantic models as stage contracts (no mutable state between steps)
  - asyncio.gather for parallel work WITHIN each step
  - Context object used only for passing timeout/config, not as a message bus
  - Sync .query() wrapper via asyncio.run() for CLI/script usage

Usage:
    engine = QueryEngine()

    # Async (FastAPI, etc.)
    bundle = await engine.aquery(UserQuery(text="..."))

    # Sync (CLI, scripts)
    bundle = engine.query(UserQuery(text="..."))
"""

from __future__ import annotations

import asyncio
from typing import Any

from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from loguru import logger

from ingestion_agent.query.models import (
    ContextBundle,
    ProcessedQuery,
    RankedHits,
    RawHits,
    UserQuery,
)
from ingestion_agent.query.stages.postprocess import postprocess
from ingestion_agent.query.stages.process import process_query
from ingestion_agent.query.stages.retrieve import retrieve
from ingestion_agent.query.stages.select import select_context


# ── Workflow Events ────────────────────────────────────────────────────────────


class QueryStartEvent(StartEvent):
    """Carries the user's query into the workflow."""

    user_query: UserQuery


class ProcessedQueryEvent(Event):
    """Output of Stage 1 — passes processed query to Stage 2."""

    processed: ProcessedQuery


class RawHitsEvent(Event):
    """Output of Stage 2 — passes raw fused hits to Stage 3."""

    raw_hits: RawHits


class RankedHitsEvent(Event):
    """Output of Stage 3 — passes reranked hits to Stage 4."""

    ranked_hits: RankedHits


# ── Workflow Definition ────────────────────────────────────────────────────────


class RAGWorkflow(Workflow):
    """
    LlamaIndex Workflow that orchestrates all 4 RAG query stages.

    Each @step is a pure async function: receives one Event, returns another.
    LlamaIndex automatically wires events between steps based on type annotations.
    """

    @step
    async def process_query_step(self, ctx: Context, ev: QueryStartEvent) -> ProcessedQueryEvent:
        """Stage 1: Rewrite query, extract keywords, HyDE, decompose, embed."""
        logger.info("[workflow] Stage 1 — QueryProcessing: {!r}", ev.user_query.text[:80])
        processed = await process_query(ev.user_query)
        return ProcessedQueryEvent(processed=processed)

    @step
    async def retrieve_step(self, ctx: Context, ev: ProcessedQueryEvent) -> RawHitsEvent:
        """Stage 2: Hybrid retrieval + RRF fusion + auto-merge."""
        logger.info(
            "[workflow] Stage 2 — Retriever: rewritten={!r}",
            ev.processed.rewritten_text[:60],
        )
        raw_hits = await retrieve(ev.processed)
        logger.info("[workflow] Stage 2 — {} raw hits", len(raw_hits.hits))
        return RawHitsEvent(raw_hits=raw_hits)

    @step
    async def postprocess_step(self, ctx: Context, ev: RawHitsEvent) -> RankedHitsEvent:
        """Stage 3: Score cutoff + dedup + LLM reranking."""
        logger.info("[workflow] Stage 3 — PostProcessing: {} candidates", len(ev.raw_hits.hits))
        ranked = await postprocess(ev.raw_hits)
        logger.info("[workflow] Stage 3 — {} ranked hits", len(ranked.hits))
        return RankedHitsEvent(ranked_hits=ranked)

    @step
    async def select_context_step(self, ctx: Context, ev: RankedHitsEvent) -> StopEvent:
        """Stage 4: Token-budgeted context packing + citation assembly."""
        logger.info("[workflow] Stage 4 — ContextSelection")
        bundle = select_context(ev.ranked_hits)
        logger.info(
            "[workflow] done — {} citations, ~{} context chars",
            len(bundle.citations),
            len(bundle.packed_text),
        )
        return StopEvent(result=bundle)


# ── QueryEngine public API ─────────────────────────────────────────────────────


class QueryEngine:
    """
    High-level facade over the RAGWorkflow.

    One instance per process; thread-safe for concurrent async usage.
    """

    def __init__(self, timeout: float = 120.0) -> None:
        self._workflow = RAGWorkflow(timeout=timeout)

    async def aquery(self, query: UserQuery) -> ContextBundle:
        """Run the full 4-stage RAG pipeline and return a ContextBundle."""
        bundle = await self._workflow.run(start_event=QueryStartEvent(user_query=query))
        if not isinstance(bundle, ContextBundle):
            raise RuntimeError(f"Unexpected workflow result type: {type(bundle)}")
        return bundle

    def query(self, query: UserQuery) -> ContextBundle:
        """Synchronous wrapper — suitable for CLI / scripts."""
        return asyncio.run(self.aquery(query))
