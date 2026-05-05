"""
Pydantic v2 typed contracts between every pipeline stage.
All models are frozen (immutable) — stages must produce new instances,
never mutate inputs. This prevents silent data corruption across stage boundaries.
"""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ── Enums ─────────────────────────────────────────────────────────────────────


class ChunkLevel(IntEnum):
    SECTION = 1  # L1 — heading / class / file
    PARAGRAPH = 2  # L2 — paragraph / function
    SENTENCE = 3  # L3 — sentence / logical block


class InputType(str):
    PDF = "pdf"
    DOCX = "docx"
    MARKDOWN = "markdown"
    HTML = "html"
    TEXT = "text"
    CODE = "code"


# ── Stage 1 output ────────────────────────────────────────────────────────────


class RawDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_path: Path
    content_hash: str  # SHA-256 of raw bytes
    raw_text: str  # extracted text (possibly noisy)
    input_type: str  # "pdf" | "docx" | "markdown" | "html" | "text" | "code"
    file_extension: str  # ".pdf", ".py", etc.
    language_hint: str | None = None  # e.g. "python" for code files
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Stage 2 output ────────────────────────────────────────────────────────────


class CleanDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_path: Path
    content_hash: str
    clean_text: str
    input_type: str
    file_extension: str
    language_hint: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Stage 3 output ────────────────────────────────────────────────────────────


class NormalDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_path: Path
    content_hash: str
    normal_text: str
    input_type: str
    file_extension: str
    detected_language: str  # ISO 639-1 code e.g. "en"
    language_hint: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Stage 4 output ────────────────────────────────────────────────────────────


class HierarchicalChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # {doc_hash}:{level}:{seq}
    document_id: str  # content_hash of parent document
    parent_id: str | None  # None for L1 root chunks
    level: ChunkLevel
    content: str  # clean content — no overlap text
    overlap_prefix: str | None  # trailing sentences from previous sibling
    embed_content: str  # overlap_prefix + content — used for embedding
    position: int  # ordering within parent (0-based)
    token_count: int  # tiktoken count of embed_content
    input_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkTree(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    source_path: Path
    input_type: str
    chunks: list[HierarchicalChunk]  # flat list, relationships via parent_id

    def get_level(self, level: ChunkLevel) -> list[HierarchicalChunk]:
        return [c for c in self.chunks if c.level == level]

    def children_of(self, parent_id: str) -> list[HierarchicalChunk]:
        return sorted(
            [c for c in self.chunks if c.parent_id == parent_id],
            key=lambda c: c.position,
        )


# ── Stage 5 output ────────────────────────────────────────────────────────────


class Entity(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    label: str  # PERSON | ORG | TECH | CONCEPT | LOCATION | OTHER


class ChunkEnrichment(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str
    keywords: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


class EnrichedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    # all fields from HierarchicalChunk
    id: str
    document_id: str
    parent_id: str | None
    level: ChunkLevel
    content: str
    overlap_prefix: str | None
    embed_content: str
    position: int
    token_count: int
    input_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    # enrichment fields (None for L3 — inherited from parent at query time)
    summary: str | None = None
    keywords: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    @classmethod
    def from_chunk(
        cls,
        chunk: HierarchicalChunk,
        enrichment: ChunkEnrichment | None = None,
    ) -> "EnrichedChunk":
        base = chunk.model_dump()
        if enrichment:
            base.update(
                summary=enrichment.summary,
                keywords=enrichment.keywords,
                entities=[e.model_dump() for e in enrichment.entities],
                topics=enrichment.topics,
            )
        return cls(**base)


class EnrichedChunkTree(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    source_path: Path
    input_type: str
    chunks: list[EnrichedChunk]


# ── Stage 6 output ────────────────────────────────────────────────────────────


class EmbeddedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    document_id: str
    parent_id: str | None
    level: ChunkLevel
    content: str
    overlap_prefix: str | None
    embed_content: str
    position: int
    token_count: int
    input_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    summary: str | None = None
    keywords: list[str] = Field(default_factory=list)
    entities: list[dict[str, str]] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    embedding: list[float] = Field(default_factory=list)

    @classmethod
    def from_enriched(cls, chunk: EnrichedChunk, embedding: list[float]) -> "EmbeddedChunk":
        base = chunk.model_dump()
        base["embedding"] = embedding
        return cls(**base)


class EmbeddedChunkTree(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    source_path: Path
    input_type: str
    chunks: list[EmbeddedChunk]


# ── Stage 7 output ────────────────────────────────────────────────────────────


class IngestionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_path: Path
    document_id: str
    status: str  # "ingested" | "skipped" | "updated"
    chunks_written: int = 0
    chunks_skipped: int = 0
    duration_ms: float = 0.0
    stage_timings: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
