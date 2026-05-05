"""
HTML loader using trafilatura for boilerplate-free content extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import trafilatura


class HTMLLoader:
    """
    Loads an HTML file or URL-based content using trafilatura.
    trafilatura removes navigation, ads, and other boilerplate automatically.
    """

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        raw_html = path.read_text(encoding="utf-8", errors="replace")
        extracted = trafilatura.extract(
            raw_html,
            include_formatting=True,
            include_links=False,
            include_images=False,
            no_fallback=False,
            output_format="txt",
        )
        text = extracted or ""
        metadata: dict[str, Any] = {
            "original_size": len(raw_html),
            "extracted_size": len(text),
        }
        return text, metadata
