"""
PDF loader using pdfplumber (text + font metadata) and pymupdf (image extraction).

Text path  : pdfplumber → raw text + per-character font metadata for heading detection.
Image path : pymupdf (fitz) → raw image bytes + page number + bounding box.
             Only runs when settings.pdf_extract_images is True.
             Image bytes are stored in metadata["image_chunks"] and passed downstream
             to PDFChunkStrategy, which captions them via a vision LLM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pdfplumber

from ingestion_agent.config import settings


class PDFLoader:
    """
    Loads a PDF file and returns raw text with per-page font metadata.
    Font metadata is stored in the returned dict so the PDF chunking
    strategy can identify headings by font-size + bold attributes.

    When settings.pdf_extract_images is True, also extracts embedded images
    via pymupdf and stores them in metadata["image_chunks"] as a list of dicts:
        {
            "page":  int,          # 1-based page number
            "index": int,          # image index within the page (0-based)
            "bytes": bytes,        # raw image bytes (PNG / JPEG / etc.)
            "ext":   str,          # file extension hint e.g. "png", "jpeg"
            "bbox":  list[float],  # [x0, y0, x1, y1] bounding box on the page
        }
    """

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        pages_text: list[str] = []
        font_metadata: list[dict] = []

        with pdfplumber.open(str(path)) as pdf:
            page_count = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
                pages_text.append(text)

                # Collect char-level font info for heading detection
                chars = page.chars or []
                page_fonts: list[dict] = []
                for ch in chars:
                    page_fonts.append(
                        {
                            "text": ch.get("text", ""),
                            "size": round(ch.get("size", 0), 1),
                            "fontname": ch.get("fontname", ""),
                            "bold": "Bold" in (ch.get("fontname") or ""),
                            "x0": ch.get("x0"),
                            "top": ch.get("top"),
                            "page": page_num,
                        }
                    )
                font_metadata.append({"page": page_num, "chars": page_fonts})

        full_text = "\n\n".join(pages_text)
        metadata: dict[str, Any] = {
            "page_count": page_count,
            "font_metadata": font_metadata,
        }

        # ── Image extraction (optional) ────────────────────────────────────────
        if settings.pdf_extract_images:
            metadata["image_chunks"] = self._extract_images(path)

        return full_text, metadata

    # ── Image extraction via pymupdf ───────────────────────────────────────────

    def _extract_images(self, path: Path) -> list[dict[str, Any]]:
        """
        Extract all embedded raster images from the PDF using pymupdf (fitz).
        Returns a list of image dicts sorted by (page, index).
        Small or degenerate images (< 100 bytes) are skipped.
        """
        try:
            import fitz  # pymupdf — optional dependency
        except ImportError as exc:
            raise ImportError(
                "pymupdf is required for PDF image extraction. Install it with: pip install pymupdf"
            ) from exc

        image_chunks: list[dict[str, Any]] = []

        with fitz.open(str(path)) as fitz_doc:
            for page_idx in range(fitz_doc.page_count):  # type: ignore[attr-defined]
                page = fitz_doc[page_idx]
                page_num = page_idx + 1
                for img_index, img_ref in enumerate(page.get_images(full=True)):
                    xref = img_ref[0]
                    try:
                        base_image = fitz_doc.extract_image(xref)
                    except Exception:
                        continue  # skip unextractable images silently

                    image_bytes: bytes = base_image.get("image", b"")
                    if len(image_bytes) < 100:
                        continue  # skip trivially small / empty images

                    # Bounding box: fitz returns a Rect; convert to plain list
                    try:
                        bbox_result = page.get_image_bbox(img_ref)
                        # get_image_bbox may return Rect or (Rect, Matrix) depending on version
                        bbox_rect = (
                            bbox_result[0] if isinstance(bbox_result, tuple) else bbox_result
                        )
                        bbox: list[float] = [
                            float(bbox_rect.x0),  # type: ignore[union-attr]
                            float(bbox_rect.y0),  # type: ignore[union-attr]
                            float(bbox_rect.x1),  # type: ignore[union-attr]
                            float(bbox_rect.y1),  # type: ignore[union-attr]
                        ]
                    except Exception:
                        bbox = []

                    image_chunks.append(
                        {
                            "page": page_num,
                            "index": img_index,
                            "bytes": image_bytes,
                            "ext": base_image.get("ext", "png"),
                            "bbox": bbox,
                        }
                    )

        return image_chunks
