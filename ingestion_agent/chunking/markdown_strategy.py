"""
Markdown Hierarchical Chunking Strategy.

Hierarchy:
  L1 → # and ## headings (plus text before first heading as implicit L1)
  L2 → blank-line separated paragraphs under each heading
  L3 → sentences within each paragraph

Overlap:
  L2: last sentence of previous L2 sibling (same parent L1)
  L3: last sentence of previous L3 sibling (same parent L2)

L1 cap: 2048 tokens.
"""

from __future__ import annotations

import re

from ingestion_agent.chunking.base import (
    build_embed_content,
    count_tokens,
    get_overlap_prefix,
    make_chunk_id,
    split_into_sentences,
)
from ingestion_agent.chunking.docx_strategy import _split_l1
from ingestion_agent.config import settings
from ingestion_agent.pipeline.models import ChunkLevel, ChunkTree, HierarchicalChunk, NormalDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_BLANK_LINE = re.compile(r"\n{2,}")


class MarkdownChunkStrategy:
    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        text = doc.normal_text
        sections = _split_by_headings(text)
        chunks: list[HierarchicalChunk] = []
        seq = 0

        for sec_pos, (heading, body) in enumerate(sections):
            section_text = (f"{heading}\n\n{body}" if heading else body).strip()
            if not section_text:
                continue

            l1_siblings = _split_l1(section_text, doc.content_hash, seq, sec_pos, "markdown")

            for l1_chunk in l1_siblings:
                chunks.append(l1_chunk)
                seq += 1

                paragraphs = [p.strip() for p in _BLANK_LINE.split(body) if p.strip()]
                prev_l2_sents: list[str] = []

                for para_pos, para in enumerate(paragraphs):
                    overlap = get_overlap_prefix(prev_l2_sents, settings.chunk_overlap_sentences)
                    embed = build_embed_content(overlap, para)
                    l2_id = make_chunk_id(doc.content_hash, ChunkLevel.PARAGRAPH, seq)
                    l2_chunk = HierarchicalChunk(
                        id=l2_id,
                        document_id=doc.content_hash,
                        parent_id=l1_chunk.id,
                        level=ChunkLevel.PARAGRAPH,
                        content=para,
                        overlap_prefix=overlap,
                        embed_content=embed,
                        position=para_pos,
                        token_count=count_tokens(embed),
                        input_type="markdown",
                        metadata={},
                    )
                    chunks.append(l2_chunk)
                    seq += 1

                    sents = split_into_sentences(para)
                    prev_l2_sents = sents
                    prev_s: list[str] = []

                    for s_pos, sent in enumerate(sents):
                        s_overlap = get_overlap_prefix(prev_s, settings.chunk_overlap_sentences)
                        s_embed = build_embed_content(s_overlap, sent)
                        chunks.append(
                            HierarchicalChunk(
                                id=make_chunk_id(doc.content_hash, ChunkLevel.SENTENCE, seq),
                                document_id=doc.content_hash,
                                parent_id=l2_id,
                                level=ChunkLevel.SENTENCE,
                                content=sent,
                                overlap_prefix=s_overlap,
                                embed_content=s_embed,
                                position=s_pos,
                                token_count=count_tokens(s_embed),
                                input_type="markdown",
                                metadata={},
                            )
                        )
                        seq += 1
                        prev_s = [sent]

        return ChunkTree(
            document_id=doc.content_hash,
            source_path=doc.source_path,
            input_type="markdown",
            chunks=chunks,
        )


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """
    Split markdown into (heading_line, body_text) tuples.
    Text before first heading is an unnamed section ("").
    Only split on H1 and H2 to form L1 boundaries.
    """
    sections: list[tuple[str, str]] = []
    # Find all H1/H2 headings
    pattern = re.compile(r"^(#{1,2}\s+.+)$", re.MULTILINE)
    positions = [(m.start(), m.group(0)) for m in pattern.finditer(text)]

    if not positions:
        return [("", text)]

    # Text before first heading
    if positions[0][0] > 0:
        sections.append(("", text[: positions[0][0]].strip()))

    for i, (start, heading) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        body = text[start + len(heading) : end].strip()
        sections.append((heading, body))

    return sections
