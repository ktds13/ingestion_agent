"""
Docstore adapter — fetches parent chunks for auto-merge and breadcrumb resolution.

Auto-merge: when >= `merge_threshold` L3 siblings share a L2 parent,
            replace them all with the L2 parent chunk (less noise, better context).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row

from ingestion_agent.config import settings
from ingestion_agent.query.models import ChunkHit


async def _connect() -> psycopg.AsyncConnection:  # type: ignore[type-arg]
    conn = await psycopg.AsyncConnection.connect(
        settings.database_url,
        row_factory=dict_row,
        autocommit=True,
    )
    await register_vector_async(conn)
    return conn


async def fetch_chunks_by_ids(chunk_ids: list[str]) -> dict[str, dict]:
    """
    Fetch full chunk rows for the given IDs.
    Returns a mapping {chunk_id: row_dict}.
    """
    if not chunk_ids:
        return {}
    conn = await _connect()
    try:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    c.id::text     AS chunk_id,
                    c.document_id::text,
                    d.source_path,
                    c.level,
                    c.position,
                    c.parent_id::text  AS parent_id,
                    c.content,
                    c.summary,
                    c.keywords
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id::text = ANY(%s)
                """,
                [chunk_ids],
            )
            rows = await cur.fetchall()
    finally:
        await conn.close()
    return {str(r["chunk_id"]): r for r in rows}


async def auto_merge(
    hits: list[ChunkHit],
    merge_threshold: int = 3,
) -> list[ChunkHit]:
    """
    Hierarchical auto-merge: when >= `merge_threshold` L3 chunks share the
    same L2 parent, replace them with their parent chunk.

    Mirrors LlamaIndex AutoMergingRetriever behaviour against our Postgres schema.
    """
    if merge_threshold <= 0:
        return hits

    # Group L3 hits by parent_id
    l3_by_parent: dict[str, list[ChunkHit]] = defaultdict(list)
    other_hits: list[ChunkHit] = []

    for hit in hits:
        if hit.level == 3 and hit.parent_id:
            l3_by_parent[hit.parent_id].append(hit)
        else:
            other_hits.append(hit)

    # Collect parent IDs that qualify for promotion
    promote_ids = [
        pid for pid, children in l3_by_parent.items() if len(children) >= merge_threshold
    ]

    if not promote_ids:
        return hits

    # Fetch parent rows from DB
    parent_rows = await fetch_chunks_by_ids(promote_ids)

    merged: list[ChunkHit] = list(other_hits)
    promoted_parent_ids: set[str] = set()

    for parent_id, children in l3_by_parent.items():
        if parent_id in parent_rows and len(children) >= merge_threshold:
            row = parent_rows[parent_id]
            # Use the average score of the children as the parent score
            avg_score = sum(c.score for c in children) / len(children)
            merged.append(
                ChunkHit(
                    chunk_id=str(row["chunk_id"]),
                    document_id=str(row["document_id"]),
                    source_path=row.get("source_path", ""),
                    level=row.get("level", 2),
                    position=row.get("position", 0),
                    parent_id=str(row["parent_id"]) if row.get("parent_id") else None,
                    content=row.get("content", ""),
                    summary=row.get("summary"),
                    keywords=list(row.get("keywords") or []),
                    score=avg_score,
                )
            )
            promoted_parent_ids.add(parent_id)
        else:
            # Not enough siblings — keep individual L3 chunks
            merged.extend(children)

    # De-duplicate by chunk_id (a parent may have been returned by vector search too)
    seen: set[str] = set()
    result: list[ChunkHit] = []
    for h in sorted(merged, key=lambda x: x.score, reverse=True):
        if h.chunk_id not in seen:
            seen.add(h.chunk_id)
            result.append(h)

    return result
