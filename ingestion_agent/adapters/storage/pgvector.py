"""
pgvector storage adapter.

Handles:
- Connection pool (psycopg3 AsyncConnectionPool)
- Content-hash deduplication check
- Document upsert
- Bulk chunk upsert with ON CONFLICT DO UPDATE
- Cascaded delete on hash change (re-ingest)
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector_async
from loguru import logger

from ingestion_agent.config import settings
from ingestion_agent.pipeline.models import EmbeddedChunk


async def get_connection() -> psycopg.AsyncConnection:
    """Open a single async connection. Caller must close it."""
    conn = await psycopg.AsyncConnection.connect(
        settings.database_url,
        row_factory=dict_row,
        autocommit=False,
    )
    await register_vector_async(conn)
    return conn


async def check_document_hash(conn: psycopg.AsyncConnection, source_path: str) -> str | None:
    """
    Return the stored content_hash for the given source_path, or None if not found.
    """
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT content_hash FROM documents WHERE source_path = %s",
            (source_path,),
        )
        row = await cur.fetchone()
        return row["content_hash"] if row else None


async def delete_document(conn: psycopg.AsyncConnection, source_path: str) -> None:
    """Delete document and all its chunks (CASCADE)."""
    async with conn.cursor() as cur:
        await cur.execute(
            "DELETE FROM documents WHERE source_path = %s",
            (source_path,),
        )
    logger.info(f"[store] Deleted existing document for {source_path!r}")


async def upsert_document(
    conn: psycopg.AsyncConnection,
    source_path: str,
    content_hash: str,
    input_type: str,
    metadata: dict,
) -> str:
    """Upsert document row and return the document UUID."""
    async with conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO documents (source_path, content_hash, input_type, metadata)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (source_path) DO UPDATE
                SET content_hash = EXCLUDED.content_hash,
                    input_type   = EXCLUDED.input_type,
                    metadata     = EXCLUDED.metadata,
                    ingested_at  = now()
            RETURNING id
            """,
            (source_path, content_hash, input_type, json.dumps(metadata)),
        )
        row = await cur.fetchone()
        return str(row["id"])  # type: ignore[index]


async def bulk_upsert_chunks(
    conn: psycopg.AsyncConnection,
    chunks: list[EmbeddedChunk],
    document_uuid: str,
) -> int:
    """
    Bulk upsert all chunks.
    Uses executemany for efficiency. Returns number of rows written.
    """
    if not chunks:
        return 0

    rows = [
        (
            chunk.id,
            document_uuid,
            chunk.parent_id,
            int(chunk.level),
            chunk.content,
            chunk.overlap_prefix,
            chunk.summary,
            chunk.keywords,
            json.dumps([e if isinstance(e, dict) else e.model_dump() for e in chunk.entities]),
            chunk.topics,
            chunk.embedding if chunk.embedding else None,
            chunk.token_count,
            chunk.position,
            json.dumps(chunk.metadata),
        )
        for chunk in chunks
    ]

    async with conn.cursor() as cur:
        await cur.executemany(
            """
            INSERT INTO chunks (
                id, document_id, parent_id, level, content, overlap_prefix,
                summary, keywords, entities, topics, embedding,
                token_count, position, metadata
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s::jsonb, %s, %s,
                %s, %s, %s::jsonb
            )
            ON CONFLICT (id) DO UPDATE SET
                content        = EXCLUDED.content,
                overlap_prefix = EXCLUDED.overlap_prefix,
                summary        = EXCLUDED.summary,
                keywords       = EXCLUDED.keywords,
                entities       = EXCLUDED.entities,
                topics         = EXCLUDED.topics,
                embedding      = EXCLUDED.embedding,
                token_count    = EXCLUDED.token_count,
                position       = EXCLUDED.position,
                metadata       = EXCLUDED.metadata
            """,
            rows,
        )

    return len(rows)
