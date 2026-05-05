"""
Stage 1 — Inject

Responsibilities:
- Detect file type by extension
- Route to the correct loader adapter
- Compute SHA-256 content hash (deduplication anchor)
- Produce RawDocument with raw text + loader metadata

This stage performs NO cleaning or transformation. It only reads and routes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from loguru import logger

from ingestion_agent.adapters.loaders.code import CodeLoader
from ingestion_agent.adapters.loaders.docx import DocxLoader
from ingestion_agent.adapters.loaders.html import HTMLLoader
from ingestion_agent.adapters.loaders.markdown import MarkdownLoader
from ingestion_agent.adapters.loaders.pdf import PDFLoader
from ingestion_agent.adapters.loaders.registry import resolve_input_type, resolve_language
from ingestion_agent.adapters.loaders.text import TextLoader
from ingestion_agent.pipeline.models import RawDocument

_LOADERS = {
    "pdf": PDFLoader(),
    "docx": DocxLoader(),
    "html": HTMLLoader(),
    "markdown": MarkdownLoader(),
    "text": TextLoader(),
    "code": CodeLoader(),
}


def run(path: Path) -> RawDocument:
    """
    Load a file and return a RawDocument.
    Raises FileNotFoundError if the path does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")

    input_type = resolve_input_type(path)
    language_hint = resolve_language(path)
    loader = _LOADERS.get(input_type, _LOADERS["text"])

    logger.debug(f"[inject] Loading {path.name!r} as type={input_type!r}")

    raw_bytes = path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    raw_text, metadata = loader.load(path)

    logger.info(f"[inject] {path.name!r} → {len(raw_text):,} chars | hash={content_hash[:12]}...")

    return RawDocument(
        source_path=path,
        content_hash=content_hash,
        raw_text=raw_text,
        input_type=input_type,
        file_extension=path.suffix.lower(),
        language_hint=language_hint,
        metadata=metadata,
    )
