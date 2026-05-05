"""
Frozen Pydantic v2 contracts between the four query pipeline stages.

Pipeline:
    UserQuery
      → [QueryProcessing]  ProcessedQuery
      → [Retriever]        RawHits
      → [PostProcessing]   RankedHits
      → [ContextSelection] ContextBundle
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ── Input ─────────────────────────────────────────────────────────────────────


class RetrievalFilters(BaseModel, frozen=True):
    """Optional filters applied during vector/keyword search."""

    input_type: Optional[str] = None  # e.g. "pdf", "markdown", "code"
    source_path: Optional[str] = None  # exact source path prefix filter


class UserQuery(BaseModel, frozen=True):
    """Entry point: raw user question + retrieval settings."""

    text: str = Field(..., description="The user's natural language question")
    top_k: int = Field(default=20, ge=1, le=100)
    filters: Optional[RetrievalFilters] = None
    max_context_tokens: int = Field(default=6000, description="Token budget for packed context")
    conversation_history: list[dict[str, str]] = Field(
        default_factory=list,
        description="Prior conversation turns [{role, content}]",
    )


# ── Stage 1 output ────────────────────────────────────────────────────────────


class ProcessedQuery(BaseModel, frozen=True):
    """Output of the QueryProcessing stage."""

    original_text: str
    rewritten_text: str = Field(description="LLM-rewritten, search-optimised query")
    keywords: list[str] = Field(default_factory=list)
    sub_questions: list[str] = Field(
        default_factory=list,
        description="Up to 3 decomposed sub-questions (empty if decomposition disabled)",
    )
    query_embedding: list[float] = Field(description="Embedding of the rewritten query")
    hyde_embedding: Optional[list[float]] = Field(
        default=None,
        description="Embedding of the hypothetical answer document (HyDE)",
    )
    sub_embeddings: list[list[float]] = Field(
        default_factory=list,
        description="Embeddings of each sub-question",
    )
    # Pass-through for downstream stages
    top_k: int
    filters: Optional[RetrievalFilters]
    max_context_tokens: int
    conversation_history: list[dict[str, str]]


# ── Stage 2 output ────────────────────────────────────────────────────────────


class ChunkHit(BaseModel, frozen=True):
    """A single retrieved chunk with its metadata and relevance score."""

    chunk_id: str
    document_id: str
    source_path: str
    level: int  # 1=section, 2=paragraph, 3=sentence
    position: int
    parent_id: Optional[str]
    content: str
    summary: Optional[str]
    keywords: list[str] = Field(default_factory=list)
    score: float = Field(description="Fused RRF score (higher = more relevant)")


class RawHits(BaseModel, frozen=True):
    """Output of the Retriever stage — fused, de-duped hit list."""

    hits: list[ChunkHit]
    # Pass-through
    rewritten_text: str
    keywords: list[str]
    max_context_tokens: int
    conversation_history: list[dict[str, str]]


# ── Stage 3 output ────────────────────────────────────────────────────────────


class RankedHits(BaseModel, frozen=True):
    """Output of the PostProcessing stage — reranked, trimmed hit list."""

    hits: list[ChunkHit]
    # Pass-through
    rewritten_text: str
    keywords: list[str]
    max_context_tokens: int
    conversation_history: list[dict[str, str]]


# ── Stage 4 output ────────────────────────────────────────────────────────────


class Citation(BaseModel, frozen=True):
    """Source reference for a single context chunk."""

    index: int
    chunk_id: str
    source: str  # filename only
    source_path: str
    level: int
    breadcrumb: str
    score: float
    preview: str


class ContextBundle(BaseModel, frozen=True):
    """Final output — ready-to-use context + citations for the LLM."""

    packed_text: str = Field(description="Numbered context blocks for the LLM prompt")
    citations: list[Citation]
    rewritten_text: str
    keywords: list[str]
    conversation_history: list[dict[str, str]]
