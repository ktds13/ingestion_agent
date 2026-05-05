"""
Markdown loader — preserves heading structure as metadata for chunking.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


class MarkdownLoader:
    """
    Loads a Markdown file and returns raw text + heading structure metadata.
    Heading positions enable the Markdown chunking strategy to identify L1 boundaries.
    """

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        text = path.read_text(encoding="utf-8", errors="replace")

        headings: list[dict[str, Any]] = []
        for match in _HEADING_RE.finditer(text):
            level = len(match.group(1))
            headings.append(
                {
                    "level": level,
                    "title": match.group(2).strip(),
                    "start": match.start(),
                    "end": match.end(),
                }
            )

        metadata: dict[str, Any] = {"headings": headings}
        return text, metadata
