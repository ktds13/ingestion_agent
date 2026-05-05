"""
Unit tests for PDFChunkStrategy — text chunking and image chunk support.

Image-related tests patch settings.pdf_extract_images and
image_captioner.caption_images so no real API calls or pymupdf
installation is required.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy
from ingestion_agent.pipeline.models import ChunkLevel, NormalDocument


# ── Helpers ────────────────────────────────────────────────────────────────────


def _doc(text: str, metadata: dict | None = None) -> NormalDocument:
    return NormalDocument(
        source_path=Path("test.pdf"),
        content_hash="cafebabe1234",
        normal_text=text,
        input_type="pdf",
        file_extension=".pdf",
        detected_language="en",
        metadata=metadata or {},
    )


PDF_SAMPLE = """\
Introduction

This is the introduction paragraph. It explains the purpose of the document.
A second sentence follows here for completeness.

Background

The background section provides context and prior work.
Another sentence to ensure sentences are split correctly.

Conclusion

The conclusion summarises findings.
"""

# ── Text chunking tests (unchanged behaviour) ──────────────────────────────────


class TestPDFChunkStrategyText:
    def setup_method(self):
        self.strategy = PDFChunkStrategy()

    def test_produces_all_three_levels(self):
        tree = self.strategy.build_tree(_doc(PDF_SAMPLE))
        levels = {c.level for c in tree.chunks}
        assert ChunkLevel.SECTION in levels
        assert ChunkLevel.PARAGRAPH in levels
        assert ChunkLevel.SENTENCE in levels

    def test_l1_has_no_parent(self):
        tree = self.strategy.build_tree(_doc(PDF_SAMPLE))
        l1 = [c for c in tree.chunks if c.level == ChunkLevel.SECTION]
        assert all(c.parent_id is None for c in l1)

    def test_l2_parent_is_l1(self):
        tree = self.strategy.build_tree(_doc(PDF_SAMPLE))
        l1_ids = {c.id for c in tree.chunks if c.level == ChunkLevel.SECTION}
        l2 = [c for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH]
        assert all(c.parent_id in l1_ids for c in l2)

    def test_l3_parent_is_l2(self):
        tree = self.strategy.build_tree(_doc(PDF_SAMPLE))
        l2_ids = {c.id for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH}
        l3 = [c for c in tree.chunks if c.level == ChunkLevel.SENTENCE]
        assert all(c.parent_id in l2_ids for c in l3)

    def test_chunk_ids_unique(self):
        tree = self.strategy.build_tree(_doc(PDF_SAMPLE))
        ids = [c.id for c in tree.chunks]
        assert len(ids) == len(set(ids))

    def test_document_id_matches(self):
        tree = self.strategy.build_tree(_doc(PDF_SAMPLE))
        assert tree.document_id == "cafebabe1234"

    def test_no_image_chunks_when_feature_off(self):
        """With pdf_extract_images=False (default) no image chunks should appear."""
        image_meta = [{"page": 1, "index": 0, "bytes": b"fake", "ext": "png", "bbox": []}]
        with patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings:
            mock_settings.pdf_extract_images = False
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            tree = self.strategy.build_tree(_doc(PDF_SAMPLE, {"image_chunks": image_meta}))

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        assert len(image_chunks) == 0


# ── Image chunk tests ─────────────────────────────────────────────────────────


class TestPDFChunkStrategyImages:
    def setup_method(self):
        self.strategy = PDFChunkStrategy()

    def _make_image_meta(self, count: int = 2) -> list[dict]:
        return [
            {
                "page": i + 1,
                "index": 0,
                "bytes": b"\x89PNG\r\n" + bytes(range(50)),  # minimal fake PNG bytes
                "ext": "png",
                "bbox": [10.0, 20.0, 110.0, 120.0],
            }
            for i in range(count)
        ]

    def _build_with_images(self, image_meta: list[dict], captions: list[str]) -> object:
        """Build a ChunkTree with image extraction enabled and captioner mocked."""
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            # Re-import inside patch scope so build_tree uses mocked settings
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            return _S().build_tree(doc)

    def test_image_chunks_created(self):
        image_meta = self._make_image_meta(2)
        captions = ["A diagram showing a flowchart.", "A bar chart of sales data."]

        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        assert len(image_chunks) == 2

    def test_image_chunk_is_l1(self):
        image_meta = self._make_image_meta(1)
        captions = ["A photo of a server rack."]
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        assert all(c.level == ChunkLevel.SECTION for c in image_chunks)

    def test_image_chunk_has_no_parent(self):
        image_meta = self._make_image_meta(1)
        captions = ["A table of financial results."]
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        assert all(c.parent_id is None for c in image_chunks)

    def test_image_chunk_content_is_caption(self):
        image_meta = self._make_image_meta(1)
        expected_caption = "A detailed architecture diagram showing microservices."
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=[expected_caption],
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        assert image_chunks[0].content == expected_caption
        assert image_chunks[0].embed_content == expected_caption

    def test_image_chunk_metadata_fields(self):
        image_meta = self._make_image_meta(1)
        captions = ["A pie chart."]
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        img = next(c for c in tree.chunks if c.metadata.get("is_image"))
        assert img.metadata["is_image"] is True
        assert img.metadata["page"] == 1
        assert img.metadata["image_index"] == 0
        assert isinstance(img.metadata["bbox"], list)
        assert "image_b64" in img.metadata
        assert len(img.metadata["image_b64"]) > 0  # non-empty base64

    def test_image_chunk_ids_unique_from_text_chunks(self):
        image_meta = self._make_image_meta(2)
        captions = ["Image one description.", "Image two description."]
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        all_ids = [c.id for c in tree.chunks]
        assert len(all_ids) == len(set(all_ids)), "All chunk IDs must be unique"

    def test_no_image_chunks_when_metadata_empty(self):
        """If image_chunks key is absent, no image chunks should appear."""
        doc = _doc(PDF_SAMPLE, {})  # no image_chunks key
        with patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings:
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        assert len(image_chunks) == 0

    def test_image_chunks_sorted_by_page(self):
        """Images should appear in page order regardless of input order."""
        image_meta = [
            {"page": 3, "index": 0, "bytes": b"x" * 200, "ext": "png", "bbox": []},
            {"page": 1, "index": 0, "bytes": b"x" * 200, "ext": "png", "bbox": []},
            {"page": 2, "index": 0, "bytes": b"x" * 200, "ext": "png", "bbox": []},
        ]
        captions = ["Page 3 image.", "Page 1 image.", "Page 2 image."]
        doc = _doc(PDF_SAMPLE, {"image_chunks": image_meta})
        with (
            patch("ingestion_agent.chunking.pdf_strategy.settings") as mock_settings,
            patch(
                "ingestion_agent.chunking.image_captioner.caption_images",
                return_value=captions,
            ),
        ):
            mock_settings.pdf_extract_images = True
            mock_settings.chunk_overlap_sentences = 1
            mock_settings.l1_max_tokens = 2048
            from ingestion_agent.chunking.pdf_strategy import PDFChunkStrategy as _S

            tree = _S().build_tree(doc)

        image_chunks = [c for c in tree.chunks if c.metadata.get("is_image")]
        pages = [c.metadata["page"] for c in image_chunks]
        assert pages == sorted(pages), "Image chunks must be ordered by page"
