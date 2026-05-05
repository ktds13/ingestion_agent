"""
DOCX loader using python-docx.
Preserves Heading 1/2/3 paragraph styles for hierarchy detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import docx


class DocxLoader:
    """
    Loads a .docx file and returns plain text with paragraph style metadata.
    Style metadata enables the DOCX chunking strategy to identify section headings.
    """

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        doc = docx.Document(str(path))
        paragraphs_meta: list[dict[str, Any]] = []
        text_parts: list[str] = []

        for idx, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if not text:
                continue
            style_name = para.style.name if para.style else "Normal"
            paragraphs_meta.append(
                {
                    "index": idx,
                    "style": style_name,
                    "is_heading": style_name.startswith("Heading"),
                    "heading_level": _heading_level(style_name),
                    "text": text,
                }
            )
            text_parts.append(text)

        full_text = "\n\n".join(text_parts)
        metadata = {"paragraphs": paragraphs_meta}
        return full_text, metadata


def _heading_level(style_name: str) -> int | None:
    """Return heading level (1-6) or None for non-headings."""
    if style_name.startswith("Heading"):
        parts = style_name.split()
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None
