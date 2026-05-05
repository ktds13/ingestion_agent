"""
Plain Text Hierarchical Chunking Strategy.

No structural signals — uses pure heuristics:
  L1 → 2+ consecutive blank lines = section break
  L2 → 1 blank line = paragraph break
  L3 → sentence-split within paragraphs

Overlap:
  L2: last sentence of previous L2 sibling
  L3: last sentence of previous L3 sibling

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

_SECTION_SPLIT = re.compile(r"\n{3,}")
_PARA_SPLIT = re.compile(r"\n{2,}")


class TextChunkStrategy:
    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        sections = [s.strip() for s in _SECTION_SPLIT.split(doc.normal_text) if s.strip()]
        if not sections:
            sections = [doc.normal_text.strip()]

        chunks: list[HierarchicalChunk] = []
        seq = 0

        for sec_pos, section_text in enumerate(sections):
            l1_siblings = _split_l1(section_text, doc.content_hash, seq, sec_pos, "text")

            for l1_chunk in l1_siblings:
                chunks.append(l1_chunk)
                seq += 1

                paragraphs = [p.strip() for p in _PARA_SPLIT.split(l1_chunk.content) if p.strip()]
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
                        input_type="text",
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
                                input_type="text",
                                metadata={},
                            )
                        )
                        seq += 1
                        prev_s = [sent]

        return ChunkTree(
            document_id=doc.content_hash,
            source_path=doc.source_path,
            input_type="text",
            chunks=chunks,
        )
