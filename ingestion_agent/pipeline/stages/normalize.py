"""
Stage 3 — Normalize

Responsibilities:
- Unicode NFC normalization (canonical composed form)
- Smart quote / dash normalization to ASCII equivalents
- Whitespace normalization (single spaces, consistent newlines)
- Language detection (stored in metadata, used at query time)
- Code files: skip language detection, preserve indentation

Does NOT lowercase text — embedding models handle case internally.
"""

from __future__ import annotations

import re
import unicodedata

from langdetect import DetectorFactory, detect, LangDetectException
from loguru import logger

from ingestion_agent.pipeline.models import CleanDocument, NormalDocument

# Ensure deterministic language detection across runs
DetectorFactory.seed = 42

# Smart punctuation → ASCII
_SMART_QUOTES = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
        "\u2013": "-",  # en dash
        "\u2014": "--",  # em dash
        "\u2026": "...",  # ellipsis
        "\u00a0": " ",  # non-breaking space
        "\u2009": " ",  # thin space
        "\u200a": " ",  # hair space
    }
)

# Multiple spaces within a line (preserve newlines)
_MULTI_SPACE = re.compile(r"[ \t]+")
# Trailing whitespace on each line
_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
# Windows line endings
_CRLF = re.compile(r"\r\n?")


def run(doc: CleanDocument) -> NormalDocument:
    text = doc.clean_text

    # Skip heavy normalization for code — preserve indentation
    if doc.input_type == "code":
        text = _CRLF.sub("\n", text)
        text = text.translate(_SMART_QUOTES)
        detected_lang = doc.language_hint or "code"
    else:
        # 1. Unicode NFC
        text = unicodedata.normalize("NFC", text)

        # 2. Smart punctuation
        text = text.translate(_SMART_QUOTES)

        # 3. Normalize line endings
        text = _CRLF.sub("\n", text)

        # 4. Collapse inline spaces (preserve newlines)
        lines = text.split("\n")
        lines = [_MULTI_SPACE.sub(" ", line) for line in lines]
        text = "\n".join(lines)

        # 5. Strip trailing whitespace per line
        text = _TRAILING_WS.sub("", text)

        # 6. Normalize excessive blank lines to max 2
        text = re.sub(r"\n{3,}", "\n\n\n", text)

        # 7. Detect language
        detected_lang = _detect_language(text)

    normal_text = text.strip()
    logger.info(f"[normalize] {doc.source_path.name!r} | lang={detected_lang!r}")

    return NormalDocument(
        source_path=doc.source_path,
        content_hash=doc.content_hash,
        normal_text=normal_text,
        input_type=doc.input_type,
        file_extension=doc.file_extension,
        detected_language=detected_lang,
        language_hint=doc.language_hint,
        metadata=doc.metadata,
    )


def _detect_language(text: str) -> str:
    """Detect language of text. Returns 'unknown' on failure."""
    # Use first 1000 chars — sufficient for detection, much faster
    sample = text[:1000].strip()
    if len(sample) < 20:
        return "unknown"
    try:
        return detect(sample)
    except LangDetectException:
        return "unknown"
