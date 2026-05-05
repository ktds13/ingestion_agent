"""
Stage 7 — Store

Responsibilities:
- Content-hash deduplication: skip, update, or fresh ingest
- Upsert document row into `documents` table
- Bulk upsert all EmbeddedChunks into `chunks` table
- Parent-child relationships enforced via parent_id FK

Deduplication logic:
  hash matches   → SKIP (no writes)
  hash differs   → DELETE existing + CASCADE, then full upsert
  no record      → fresh upsert
"""

from __future__ import annotations

import asyncio

from loguru import logger

from ingestion_agent.adapters.storage import pgvector as db
from ingestion_agent.pipeline.models import EmbeddedChunkTree, IngestionReceipt


async def _run_async(
    tree: EmbeddedChunkTree,
    force: bool = False,
) -> IngestionReceipt:
    source_path_str = str(tree.source_path)
    conn = await db.get_connection()

    try:
        # ── Deduplication check ────────────────────────────────────────────────
        existing_hash = await db.check_document_hash(conn, source_path_str)

        if existing_hash == tree.document_id and not force:
            logger.info(f"[store] {tree.source_path.name!r} — unchanged hash, skipping")
            await conn.rollback()
            return IngestionReceipt(
                source_path=tree.source_path,
                document_id=tree.document_id,
                status="skipped",
                chunks_written=0,
                chunks_skipped=len(tree.chunks),
            )

        status = "ingested"
        if existing_hash and existing_hash != tree.document_id:
            # Hash changed — delete old record (chunks cascade)
            await db.delete_document(conn, source_path_str)
            status = "updated"

        # ── Upsert document ────────────────────────────────────────────────────
        doc_uuid = await db.upsert_document(
            conn,
            source_path=source_path_str,
            content_hash=tree.document_id,
            input_type=tree.input_type,
            metadata={},
        )

        # ── Bulk upsert chunks (sorted: L1 first, then L2, then L3) ───────────
        # FK constraint: parent must exist before child
        sorted_chunks = sorted(tree.chunks, key=lambda c: int(c.level))
        written = await db.bulk_upsert_chunks(conn, sorted_chunks, doc_uuid)

        await conn.commit()
        logger.info(f"[store] {tree.source_path.name!r} → {status} | {written} chunks written")

        return IngestionReceipt(
            source_path=tree.source_path,
            document_id=tree.document_id,
            status=status,
            chunks_written=written,
            chunks_skipped=0,
        )

    except Exception as exc:
        await conn.rollback()
        logger.error(f"[store] Failed for {tree.source_path.name!r}: {exc}")
        return IngestionReceipt(
            source_path=tree.source_path,
            document_id=tree.document_id,
            status="error",
            error=str(exc),
        )
    finally:
        await conn.close()


def run(tree: EmbeddedChunkTree, force: bool = False) -> IngestionReceipt:
    """Synchronous entry point."""
    return asyncio.run(_run_async(tree, force=force))
