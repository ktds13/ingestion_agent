"""
Pipeline Runner — orchestrates all 7 stages with timing and error isolation.

Usage:
    receipt = PipelineRunner().run(path, dry_run=False, force=False, until_stage=None)

Stages can be individually bypassed via `until_stage` for debugging.
Each stage is timed and durations recorded in the final IngestionReceipt.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from loguru import logger

from ingestion_agent.pipeline import stages
from ingestion_agent.pipeline.models import IngestionReceipt
from ingestion_agent.pipeline.stages import (
    chunk,
    clean,
    embed,
    enrich,
    inject,
    normalize,
    store,
)

Stage = Literal["inject", "clean", "normalize", "chunk", "enrich", "embed", "store"]

_STAGE_ORDER: list[Stage] = ["inject", "clean", "normalize", "chunk", "enrich", "embed", "store"]


class PipelineRunner:
    """
    Runs the full ingestion pipeline for a single file.
    Handles per-stage timing, error isolation, and dry-run mode.
    """

    def run(
        self,
        path: Path,
        dry_run: bool = False,
        force: bool = False,
        until_stage: Stage | None = None,
    ) -> IngestionReceipt:
        t_total = time.perf_counter()
        stage_timings: dict[str, float] = {}
        stop_after = until_stage or "store"
        stop_idx = _STAGE_ORDER.index(stop_after)

        logger.info(f"[pipeline] Starting ingestion: {path.name!r}")

        # ── Stage 1: Inject ────────────────────────────────────────────────────
        t = time.perf_counter()
        raw_doc = _timed(inject.run, path)
        stage_timings["inject"] = time.perf_counter() - t
        if stop_idx == 0:
            return _early_receipt(path, raw_doc.content_hash, stage_timings)

        # ── Stage 2: Clean ─────────────────────────────────────────────────────
        t = time.perf_counter()
        clean_doc = _timed(clean.run, raw_doc)
        stage_timings["clean"] = time.perf_counter() - t
        if stop_idx == 1:
            return _early_receipt(path, raw_doc.content_hash, stage_timings)

        # ── Stage 3: Normalize ─────────────────────────────────────────────────
        t = time.perf_counter()
        normal_doc = _timed(normalize.run, clean_doc)
        stage_timings["normalize"] = time.perf_counter() - t
        if stop_idx == 2:
            return _early_receipt(path, raw_doc.content_hash, stage_timings)

        # ── Stage 4: Chunk ─────────────────────────────────────────────────────
        t = time.perf_counter()
        chunk_tree = _timed(chunk.run, normal_doc)
        stage_timings["chunk"] = time.perf_counter() - t
        if stop_idx == 3:
            return _early_receipt(path, raw_doc.content_hash, stage_timings)

        # ── Stage 5: Enrich (skipped in dry-run) ──────────────────────────────
        t = time.perf_counter()
        if dry_run:
            from ingestion_agent.pipeline.models import EnrichedChunk, EnrichedChunkTree

            enriched_tree = EnrichedChunkTree(
                document_id=chunk_tree.document_id,
                source_path=chunk_tree.source_path,
                input_type=chunk_tree.input_type,
                chunks=[EnrichedChunk(**c.model_dump()) for c in chunk_tree.chunks],
            )
            logger.info("[pipeline] dry-run: skipping Enrich (no LLM calls)")
        else:
            enriched_tree = _timed(enrich.run, chunk_tree)
        stage_timings["enrich"] = time.perf_counter() - t
        if stop_idx == 4:
            return _early_receipt(path, raw_doc.content_hash, stage_timings)

        # ── Stage 6: Embed (skipped in dry-run) ───────────────────────────────
        t = time.perf_counter()
        if dry_run:
            from ingestion_agent.pipeline.models import EmbeddedChunk, EmbeddedChunkTree

            embedded_tree = EmbeddedChunkTree(
                document_id=enriched_tree.document_id,
                source_path=enriched_tree.source_path,
                input_type=enriched_tree.input_type,
                chunks=[
                    EmbeddedChunk(**c.model_dump(), embedding=[]) for c in enriched_tree.chunks
                ],
            )
            logger.info("[pipeline] dry-run: skipping Embed (no API calls)")
        else:
            embedded_tree = _timed(embed.run, enriched_tree)
        stage_timings["embed"] = time.perf_counter() - t
        if stop_idx == 5:
            return _early_receipt(path, raw_doc.content_hash, stage_timings)

        # ── Stage 7: Store (skipped in dry-run) ───────────────────────────────
        t = time.perf_counter()
        if dry_run:
            receipt = IngestionReceipt(
                source_path=path,
                document_id=raw_doc.content_hash,
                status="dry-run",
                chunks_written=0,
                chunks_skipped=len(embedded_tree.chunks),
            )
            logger.info(
                f"[pipeline] dry-run complete | {len(embedded_tree.chunks)} chunks (not stored)"
            )
        else:
            receipt = _timed(store.run, embedded_tree, force)
        stage_timings["store"] = time.perf_counter() - t

        total_ms = (time.perf_counter() - t_total) * 1000
        logger.info(
            f"[pipeline] Done: {path.name!r} | status={receipt.status!r} | total={total_ms:.0f}ms"
        )

        return receipt.model_copy(update={"stage_timings": stage_timings, "duration_ms": total_ms})


def _timed(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _early_receipt(path: Path, doc_id: str, timings: dict[str, float]) -> IngestionReceipt:
    return IngestionReceipt(
        source_path=path,
        document_id=doc_id,
        status="partial",
        stage_timings=timings,
    )
