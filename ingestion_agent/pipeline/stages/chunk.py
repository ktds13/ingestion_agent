"""
Stage 4 — Chunk

Responsibilities:
- Route to the correct ChunkStrategy based on document input_type
- Produce a ChunkTree with L1/L2/L3 HierarchicalChunk nodes
- Each chunk carries: content, overlap_prefix, embed_content, parent_id, level

This stage is purely computational — no I/O, no LLM calls.
"""

from __future__ import annotations

from loguru import logger

from ingestion_agent.chunking.registry import get_strategy
from ingestion_agent.pipeline.models import ChunkTree, NormalDocument


def run(doc: NormalDocument) -> ChunkTree:
    strategy = get_strategy(doc.input_type)
    tree = strategy.build_tree(doc)

    l1 = sum(1 for c in tree.chunks if c.level == 1)
    l2 = sum(1 for c in tree.chunks if c.level == 2)
    l3 = sum(1 for c in tree.chunks if c.level == 3)

    logger.info(
        f"[chunk] {doc.source_path.name!r} | strategy={doc.input_type!r} "
        f"| L1={l1} L2={l2} L3={l3} | total={len(tree.chunks)}"
    )

    return tree
