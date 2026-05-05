"""
Base protocol and shared utilities for all chunking strategies.
Every strategy must implement build_tree() and return a ChunkTree.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import tiktoken

from ingestion_agent.pipeline.models import ChunkLevel, ChunkTree, HierarchicalChunk, NormalDocument

_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))


def make_chunk_id(doc_hash: str, level: int, seq: int) -> str:
    return f"{doc_hash}:{level}:{seq}"


def build_embed_content(overlap_prefix: str | None, content: str) -> str:
    if overlap_prefix:
        return f"{overlap_prefix.strip()}\n\n{content.strip()}"
    return content.strip()


def split_into_sentences(text: str) -> list[str]:
    """
    Simple but robust sentence splitter.
    Uses regex for speed; falls back gracefully on edge cases.
    spaCy is used in the Normalize stage for lang detection — we avoid
    loading the model here to keep chunking fast and side-effect free.
    """
    # Split on ". ", "! ", "? " followed by capital letter or end
    pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'])")
    parts = pattern.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def get_overlap_prefix(sentences: list[str], n: int) -> str | None:
    """Return the last n sentences joined, or None."""
    if not sentences or n <= 0:
        return None
    tail = sentences[-n:]
    return " ".join(tail)


@runtime_checkable
class ChunkStrategy(Protocol):
    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        """Parse doc and produce a hierarchical ChunkTree."""
        ...
