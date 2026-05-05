"""
Stage 2 — Clean

Responsibilities:
- Remove residual HTML tags
- Strip page headers/footers (page numbers, repeated boilerplate)
- Remove zero-width and control characters
- Collapse excessive blank lines
- Deduplicate repeated boilerplate blocks via fingerprinting

This stage does NOT modify unicode encoding or whitespace normalisation —
those are handled by Stage 3 (Normalize).
"""

from __future__ import annotations

import re

from loguru import logger

from ingestion_agent.pipeline.models import CleanDocument, RawDocument

# ── Compiled patterns ─────────────────────────────────────────────────────────

# HTML tags and entities
_HTML_TAG = re.compile(r"<[^>]+>")
_HTML_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")

# Zero-width and non-printable characters (keep tabs and newlines)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b-\u200f\u202a-\u202e]")

# Page-number patterns: "Page 1 of 10", "- 1 -", "1 | P a g e"
_PAGE_NUMBER = re.compile(
    r"(?i)(?:page\s*\d+\s*(?:of\s*\d+)?|[-–]\s*\d+\s*[-–]|\d+\s*\|\s*p\s*a\s*g\s*e)",
    re.MULTILINE,
)

# Common footer/header boilerplate patterns
_BOILERPLATE_PATTERNS = [
    re.compile(
        r"(?i)^(confidential|proprietary|all rights reserved|copyright\s*©?.*)$", re.MULTILINE
    ),
    re.compile(r"(?i)^(table of contents|contents|index)$", re.MULTILINE),
    re.compile(r"(?i)^\s*www\.\S+\s*$", re.MULTILINE),
    re.compile(r"(?i)^\s*https?://\S+\s*$", re.MULTILINE),
]

# 3+ consecutive blank lines → normalise to 2 (paragraph separator)
_EXCESS_BLANK_LINES = re.compile(r"\n{4,}")

# Repeated whitespace within a line
_INLINE_SPACES = re.compile(r"[ \t]{3,}")


def run(doc: RawDocument) -> CleanDocument:
    text = doc.raw_text

    # 1. Strip HTML
    text = _HTML_TAG.sub(" ", text)
    text = _HTML_ENTITY.sub(" ", text)

    # 2. Remove control/zero-width characters
    text = _CONTROL_CHARS.sub("", text)

    # 3. Remove page numbers
    text = _PAGE_NUMBER.sub("", text)

    # 4. Remove boilerplate lines
    for pattern in _BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)

    # 5. Collapse excess inline whitespace (but preserve newlines)
    text = _INLINE_SPACES.sub(" ", text)

    # 6. Normalise excessive blank lines
    text = _EXCESS_BLANK_LINES.sub("\n\n\n", text)

    # 7. Remove duplicate paragraph-level blocks (fingerprint by first 60 chars)
    text = _dedup_paragraphs(text)

    clean_text = text.strip()
    logger.info(
        f"[clean] {doc.source_path.name!r} "
        f"{len(doc.raw_text):,} → {len(clean_text):,} chars "
        f"(-{len(doc.raw_text) - len(clean_text):,})"
    )

    return CleanDocument(
        source_path=doc.source_path,
        content_hash=doc.content_hash,
        clean_text=clean_text,
        input_type=doc.input_type,
        file_extension=doc.file_extension,
        language_hint=doc.language_hint,
        metadata=doc.metadata,
    )


def _dedup_paragraphs(text: str) -> str:
    """
    Remove exact-duplicate paragraphs. Uses first 80 chars as fingerprint
    to avoid removing structurally similar but different content.
    """
    paragraphs = re.split(r"\n{2,}", text)
    seen: set[str] = set()
    unique: list[str] = []
    for para in paragraphs:
        fingerprint = para.strip()[:80]
        if fingerprint and fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(para)
    return "\n\n".join(unique)
