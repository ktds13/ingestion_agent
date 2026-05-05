"""
Chunking strategy registry — maps input_type to the correct strategy.
"""

from __future__ import annotations

from ingestion_agent.chunking.base import ChunkStrategy
from ingestion_agent.chunking.code_strategy import CodeChunkStrategy
from ingestion_agent.chunking.docx_strategy import DocxChunkStrategy
from ingestion_agent.chunking.html_strategy import HTMLChunkStrategy
from ingestion_agent.chunking.markdown_strategy import MarkdownChunkStrategy
from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy
from ingestion_agent.chunking.text_strategy import TextChunkStrategy

_REGISTRY: dict[str, ChunkStrategy] = {
    "pdf": PDFChunkStrategy(),
    "docx": DocxChunkStrategy(),
    "markdown": MarkdownChunkStrategy(),
    "html": HTMLChunkStrategy(),
    "text": TextChunkStrategy(),
    "code": CodeChunkStrategy(),
}

_FALLBACK = TextChunkStrategy()


def get_strategy(input_type: str) -> ChunkStrategy:
    """Return the registered strategy for the given input_type, or fallback."""
    return _REGISTRY.get(input_type, _FALLBACK)
