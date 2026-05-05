"""
PDF Hierarchical Chunking Strategy.

Hierarchy:
  L1 (Section)   → detected via font-size + bold heuristics from pdfplumber metadata
  L2 (Paragraph) → text blocks between L1 headings
  L3 (Sentence)  → sentence-split within each L2 paragraph

Image chunks (optional):
  When settings.pdf_extract_images is True, PDFLoader populates
  metadata["image_chunks"] with raw image bytes extracted by pymupdf.
  build_tree() captions each image via a vision LLM and emits an additional
  L1 HierarchicalChunk per image.  Image chunks carry:
      metadata["is_image"]   = True
      metadata["page"]       = <1-based page number>
      metadata["image_index"]= <0-based index on the page>
      metadata["bbox"]       = [x0, y0, x1, y1]   (may be empty list)
      metadata["image_b64"]  = <base64-encoded image bytes>
  They flow through Enrich → Embed → Store unchanged.

Overlap:
  L2: prepend last sentence of previous L2 sibling (same parent L1)
  L3: prepend last sentence of previous L3 sibling (same parent L2)

L1 cap: 2048 tokens — oversized sections split into sibling L1 chunks.
"""

from __future__ import annotations

import base64
import re

from ingestion_agent.chunking.base import (
    build_embed_content,
    count_tokens,
    get_overlap_prefix,
    make_chunk_id,
    split_into_sentences,
)
from ingestion_agent.config import settings
from ingestion_agent.pipeline.models import ChunkLevel, ChunkTree, HierarchicalChunk, NormalDocument

_DOUBLE_NEWLINE = re.compile(r"\n{2,}")


class PDFChunkStrategy:
    """
    Uses font metadata stored in NormalDocument.metadata['font_metadata']
    to detect headings. Falls back to blank-line heuristic if no font data.

    When settings.pdf_extract_images is True, also captions images found in
    metadata['image_chunks'] and appends them as L1 image chunks.
    """

    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        font_meta = doc.metadata.get("font_metadata", [])
        sections = self._detect_sections(doc.normal_text, font_meta)
        chunks: list[HierarchicalChunk] = []
        seq = 0

        for sec_pos, section_text in enumerate(sections):
            # ── L1 section ────────────────────────────────────────────────────
            l1_chunks = self._maybe_split_l1(section_text, doc.content_hash, seq, sec_pos)
            for l1_chunk in l1_chunks:
                chunks.append(l1_chunk)
                seq += 1

                # ── L2 paragraphs ─────────────────────────────────────────────
                paragraphs = _DOUBLE_NEWLINE.split(l1_chunk.content)
                paragraphs = [p.strip() for p in paragraphs if p.strip()]
                prev_l2_sentences: list[str] = []

                for para_pos, para_text in enumerate(paragraphs):
                    overlap = get_overlap_prefix(
                        prev_l2_sentences, settings.chunk_overlap_sentences
                    )
                    embed_content = build_embed_content(overlap, para_text)

                    l2_id = make_chunk_id(doc.content_hash, ChunkLevel.PARAGRAPH, seq)
                    l2_chunk = HierarchicalChunk(
                        id=l2_id,
                        document_id=doc.content_hash,
                        parent_id=l1_chunk.id,
                        level=ChunkLevel.PARAGRAPH,
                        content=para_text,
                        overlap_prefix=overlap,
                        embed_content=embed_content,
                        position=para_pos,
                        token_count=count_tokens(embed_content),
                        input_type="pdf",
                        metadata={},
                    )
                    chunks.append(l2_chunk)
                    seq += 1

                    # Capture last sentences for next L2 overlap
                    para_sentences = split_into_sentences(para_text)
                    prev_l2_sentences = para_sentences

                    # ── L3 sentences ──────────────────────────────────────────
                    prev_sent_tail: list[str] = []
                    for sent_pos, sentence in enumerate(para_sentences):
                        s_overlap = get_overlap_prefix(
                            prev_sent_tail, settings.chunk_overlap_sentences
                        )
                        s_embed = build_embed_content(s_overlap, sentence)

                        l3_id = make_chunk_id(doc.content_hash, ChunkLevel.SENTENCE, seq)
                        chunks.append(
                            HierarchicalChunk(
                                id=l3_id,
                                document_id=doc.content_hash,
                                parent_id=l2_id,
                                level=ChunkLevel.SENTENCE,
                                content=sentence,
                                overlap_prefix=s_overlap,
                                embed_content=s_embed,
                                position=sent_pos,
                                token_count=count_tokens(s_embed),
                                input_type="pdf",
                                metadata={},
                            )
                        )
                        seq += 1
                        prev_sent_tail = [sentence]

        # ── Image chunks (optional) ────────────────────────────────────────────
        if settings.pdf_extract_images:
            image_chunks = self._build_image_chunks(doc, seq)
            chunks.extend(image_chunks)

        return ChunkTree(
            document_id=doc.content_hash,
            source_path=doc.source_path,
            input_type="pdf",
            chunks=chunks,
        )

    # ── Image chunk builder ────────────────────────────────────────────────────

    def _build_image_chunks(self, doc: NormalDocument, start_seq: int) -> list[HierarchicalChunk]:
        """
        Caption every image in metadata['image_chunks'] via vision LLM and return
        a list of L1 HierarchicalChunk objects (no L2/L3 children — images are
        self-contained).  Sorted by page then index so position ordering is stable.
        """
        from ingestion_agent.chunking.image_captioner import caption_images

        raw_images: list[dict] = doc.metadata.get("image_chunks", [])
        if not raw_images:
            return []

        # Sort by page then image index for stable ordering
        sorted_images = sorted(raw_images, key=lambda i: (i.get("page", 0), i.get("index", 0)))

        captions = caption_images(sorted_images)

        result: list[HierarchicalChunk] = []
        for position, (img, caption) in enumerate(zip(sorted_images, captions)):
            seq = start_seq + position
            chunk_id = make_chunk_id(doc.content_hash, ChunkLevel.SECTION, seq)

            # Store base64-encoded image bytes so the retrieval layer can surface
            # the original image alongside the caption.
            image_b64 = base64.b64encode(img.get("bytes", b"")).decode("utf-8")

            result.append(
                HierarchicalChunk(
                    id=chunk_id,
                    document_id=doc.content_hash,
                    parent_id=None,
                    level=ChunkLevel.SECTION,
                    content=caption,
                    overlap_prefix=None,
                    embed_content=caption,
                    position=seq,
                    token_count=count_tokens(caption),
                    input_type="pdf",
                    metadata={
                        "is_image": True,
                        "page": img.get("page"),
                        "image_index": img.get("index"),
                        "bbox": img.get("bbox", []),
                        "image_b64": image_b64,
                    },
                )
            )

        return result

    # ── Section detection ──────────────────────────────────────────────────────

    def _detect_sections(self, text: str, font_meta: list[dict]) -> list[str]:
        """
        If font metadata is available, use font-size jumps to identify headings.
        Otherwise fall back to blank-line heuristic (2+ blank lines = new section).
        """
        if not font_meta:
            return self._heuristic_sections(text)

        # Compute dominant body font size
        all_sizes = [
            ch["size"]
            for page in font_meta
            for ch in page.get("chars", [])
            if ch.get("size", 0) > 0
        ]
        if not all_sizes:
            return self._heuristic_sections(text)

        body_size = sorted(all_sizes)[len(all_sizes) // 2]  # median
        heading_threshold = body_size * 1.15  # 15% larger = heading candidate

        # Collect heading line starts by scanning chars
        heading_texts: set[str] = set()
        for page in font_meta:
            for ch in page.get("chars", []):
                if ch.get("size", 0) >= heading_threshold or ch.get("bold"):
                    heading_texts.add(ch.get("text", "").strip())

        # Split text on lines that are likely headings
        lines = text.split("\n")
        sections: list[list[str]] = [[]]
        for line in lines:
            stripped = line.strip()
            if stripped and any(stripped.startswith(h) for h in heading_texts if len(h) > 3):
                sections.append([line])
            else:
                sections[-1].append(line)

        result = ["\n".join(s).strip() for s in sections if "\n".join(s).strip()]
        return result if len(result) > 1 else self._heuristic_sections(text)

    def _heuristic_sections(self, text: str) -> list[str]:
        """Split on 2+ consecutive blank lines."""
        parts = re.split(r"\n{3,}", text)
        return [p.strip() for p in parts if p.strip()]

    def _maybe_split_l1(
        self, section_text: str, doc_hash: str, seq: int, position: int
    ) -> list[HierarchicalChunk]:
        """
        If section exceeds L1_MAX_TOKENS, split into sibling L1 chunks
        at paragraph boundaries, each respecting the token cap.
        """
        max_tokens = settings.l1_max_tokens
        if count_tokens(section_text) <= max_tokens:
            l1_id = make_chunk_id(doc_hash, ChunkLevel.SECTION, seq)
            return [
                HierarchicalChunk(
                    id=l1_id,
                    document_id=doc_hash,
                    parent_id=None,
                    level=ChunkLevel.SECTION,
                    content=section_text,
                    overlap_prefix=None,
                    embed_content=section_text,
                    position=position,
                    token_count=count_tokens(section_text),
                    input_type="pdf",
                    metadata={},
                )
            ]

        # Split at paragraphs until under cap
        paragraphs = _DOUBLE_NEWLINE.split(section_text)
        result: list[HierarchicalChunk] = []
        bucket: list[str] = []
        sibling = 0

        for para in paragraphs:
            candidate = "\n\n".join(bucket + [para])
            if count_tokens(candidate) > max_tokens and bucket:
                chunk_text = "\n\n".join(bucket)
                l1_id = make_chunk_id(doc_hash, ChunkLevel.SECTION, seq + sibling)
                result.append(
                    HierarchicalChunk(
                        id=l1_id,
                        document_id=doc_hash,
                        parent_id=None,
                        level=ChunkLevel.SECTION,
                        content=chunk_text,
                        overlap_prefix=None,
                        embed_content=chunk_text,
                        position=position + sibling,
                        token_count=count_tokens(chunk_text),
                        input_type="pdf",
                        metadata={"sibling_split": True},
                    )
                )
                sibling += 1
                bucket = [para]
            else:
                bucket.append(para)

        if bucket:
            chunk_text = "\n\n".join(bucket)
            l1_id = make_chunk_id(doc_hash, ChunkLevel.SECTION, seq + sibling)
            result.append(
                HierarchicalChunk(
                    id=l1_id,
                    document_id=doc_hash,
                    parent_id=None,
                    level=ChunkLevel.SECTION,
                    content=chunk_text,
                    overlap_prefix=None,
                    embed_content=chunk_text,
                    position=position + sibling,
                    token_count=count_tokens(chunk_text),
                    input_type="pdf",
                    metadata={"sibling_split": True} if sibling > 0 else {},
                )
            )

        return result
