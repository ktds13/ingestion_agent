"""
Plain text loader — minimal metadata, relies on heuristic chunking strategy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class TextLoader:
    """Loads plain text files (.txt, .rst, .csv, .yaml, .json, etc.)."""

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        text = path.read_text(encoding="utf-8", errors="replace")
        metadata: dict[str, Any] = {"char_count": len(text)}
        return text, metadata
