"""
Stage 4 — ContextSelection

Packs the reranked hits into a token-budgeted context string with citations.
Returns a ContextBundle ready to be injected into the LLM prompt.
"""

from __future__ import annotations

from pathlib import Path

import tiktoken

from ingestion_agent.config import settings
from ingestion_agent.query.models import Citation, ContextBundle, RankedHits

_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _breadcrumb(hit) -> str:
    name = Path(hit.source_path).name
    level_label = {1: "Section", 2: "Paragraph", 3: "Sentence"}.get(hit.level, "Chunk")
    return f"{name} › {level_label} {hit.position + 1}"


def _format_citation(index: int, source: str) -> str:
    """Format citation marker based on config."""
    if settings.query_citation_format == "markdown":
        return f"[[{index}]]({source})"
    return f"[{index}]"


def select_context(ranked: RankedHits) -> ContextBundle:
    """
    Build a numbered context string within max_context_tokens.
    Each block:  [N] <source › level pos>\\n<summary or content>
    """
    budget = ranked.max_context_tokens
    used = 0
    blocks: list[str] = []
    citations: list[Citation] = []

    for i, hit in enumerate(ranked.hits, start=1):
        content = (hit.summary or hit.content).strip()
        if not content:
            continue

        header = f"[{i}] {_breadcrumb(hit)}"
        block = f"{header}\n{content}"
        cost = _count_tokens(block)

        if used + cost > budget and citations:
            break  # budget exhausted

        blocks.append(block)
        used += cost
        citations.append(
            Citation(
                index=i,
                chunk_id=hit.chunk_id,
                source=Path(hit.source_path).name,
                source_path=hit.source_path,
                level=hit.level,
                breadcrumb=_breadcrumb(hit),
                score=round(hit.score, 4),
                preview=content[:200],
            )
        )

    return ContextBundle(
        packed_text="\n\n".join(blocks),
        citations=citations,
        rewritten_text=ranked.rewritten_text,
        keywords=ranked.keywords,
        conversation_history=ranked.conversation_history,
    )
