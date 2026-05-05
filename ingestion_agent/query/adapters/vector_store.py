"""
Low-level async database adapters for the query layer.

Provides:
  - vector_search()  — HNSW cosine ANN search via pgvector
  - keyword_search() — BM25-style full-text search (migration 002 tsvector)
                       with GIN keyword-array fallback
  - has_tsvector()   — one-time check whether migration 002 was applied
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Optional

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row

from ingestion_agent.config import settings
from ingestion_agent.query.models import ChunkHit, RetrievalFilters


# ── DB connection helper ───────────────────────────────────────────────────────


async def _connect() -> psycopg.AsyncConnection:  # type: ignore[type-arg]
    conn = await psycopg.AsyncConnection.connect(
        settings.database_url,
        row_factory=dict_row,
        autocommit=True,
    )
    await register_vector_async(conn)
    return conn


# ── Migration 002 detection ────────────────────────────────────────────────────

_tsvector_checked: Optional[bool] = None
_tsvector_lock = asyncio.Lock()


async def has_tsvector() -> bool:
    """Return True if migration 002 (content_tsv column) is present."""
    global _tsvector_checked
    if _tsvector_checked is not None:
        return _tsvector_checked
    async with _tsvector_lock:
        if _tsvector_checked is not None:
            return _tsvector_checked
        conn = await _connect()
        try:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'chunks' AND column_name = 'content_tsv'
                    LIMIT 1
                    """
                )
                row = await cur.fetchone()
                _tsvector_checked = row is not None
        finally:
            await conn.close()
    return _tsvector_checked  # type: ignore[return-value]


# ── Filter clause builder ──────────────────────────────────────────────────────


def _build_filter_clause(
    filters: Optional[RetrievalFilters],
) -> tuple[str, list]:
    """Return (WHERE clause snippet, params list) for optional filters."""
    clauses: list[str] = []
    params: list = []
    if filters:
        if filters.input_type:
            clauses.append("d.input_type = %s")
            params.append(filters.input_type)
        if filters.source_path:
            clauses.append("d.source_path LIKE %s")
            params.append(f"{filters.source_path}%")
    if clauses:
        return "AND " + " AND ".join(clauses), params
    return "", params


# ── Vector search ──────────────────────────────────────────────────────────────


async def vector_search(
    query_embedding: list[float],
    top_k: int,
    filters: Optional[RetrievalFilters] = None,
    ef_search: int = 40,
) -> list[ChunkHit]:
    """
    HNSW cosine ANN search.
    Returns up to `top_k` ChunkHit objects ordered by similarity (desc).
    """
    filter_sql, filter_params = _build_filter_clause(filters)
    conn = await _connect()
    try:
        async with conn.cursor() as cur:
            # Set HNSW ef_search for this session
            await cur.execute(f"SET hnsw.ef_search = {ef_search}")
            await cur.execute(
                f"""
                SELECT
                    c.id          AS chunk_id,
                    c.document_id::text,
                    d.source_path,
                    c.level,
                    c.position,
                    c.parent_id::text  AS parent_id,
                    c.content,
                    c.summary,
                    c.keywords,
                    1 - (c.embedding <=> %s::vector) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                {filter_sql}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                [query_embedding, *filter_params, query_embedding, top_k],
            )
            rows = await cur.fetchall()
    finally:
        await conn.close()

    return [_row_to_hit(r) for r in rows]


# ── Keyword / full-text search ─────────────────────────────────────────────────


async def keyword_search(
    keywords: list[str],
    top_k: int,
    filters: Optional[RetrievalFilters] = None,
) -> list[ChunkHit]:
    """
    BM25-style full-text search if migration 002 is present; otherwise falls
    back to keyword-array GIN overlap (@>).
    """
    if not keywords:
        return []

    filter_sql, filter_params = _build_filter_clause(filters)
    conn = await _connect()
    try:
        async with conn.cursor() as cur:
            if await has_tsvector():
                # Use generated tsvector + ts_rank for BM25 scoring.
                # websearch_to_tsquery accepts free-text phrases and OR-joined
                # terms — safe for multi-word keywords extracted by the LLM.
                # to_tsquery would fail on phrases like "start CCM project".
                tsquery = " OR ".join(keywords)
                await cur.execute(
                    f"""
                    SELECT
                        c.id          AS chunk_id,
                        c.document_id::text,
                        d.source_path,
                        c.level,
                        c.position,
                        c.parent_id::text  AS parent_id,
                        c.content,
                        c.summary,
                        c.keywords,
                        ts_rank(c.content_tsv, websearch_to_tsquery('english', %s)) AS score
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.content_tsv @@ websearch_to_tsquery('english', %s)
                    {filter_sql}
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                    [tsquery, tsquery, *filter_params, top_k],
                )
            else:
                # Fallback: GIN overlap on keywords array
                await cur.execute(
                    f"""
                    SELECT
                        c.id          AS chunk_id,
                        c.document_id::text,
                        d.source_path,
                        c.level,
                        c.position,
                        c.parent_id::text  AS parent_id,
                        c.content,
                        c.summary,
                        c.keywords,
                        cardinality(c.keywords) AS score
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.keywords && %s
                    {filter_sql}
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                    [keywords, *filter_params, top_k],
                )
            rows = await cur.fetchall()
    finally:
        await conn.close()

    return [_row_to_hit(r) for r in rows]


# ── Row → ChunkHit ─────────────────────────────────────────────────────────────


def _row_to_hit(row: dict) -> ChunkHit:
    return ChunkHit(
        chunk_id=str(row["chunk_id"]),
        document_id=str(row["document_id"]),
        source_path=row.get("source_path", ""),
        level=row.get("level", 1),
        position=row.get("position", 0),
        parent_id=str(row["parent_id"]) if row.get("parent_id") else None,
        content=row.get("content", ""),
        summary=row.get("summary"),
        keywords=list(row.get("keywords") or []),
        score=float(row.get("score", 0.0)),
    )
