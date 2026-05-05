"""
DOCX Hierarchical Chunking Strategy.

Hierarchy:
  L1 → Paragraphs with style "Heading 1" or "Heading 2"
  L2 → Normal paragraphs grouped under the nearest heading
  L3 → Sentence-split within each L2 paragraph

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
from ingestion_agent.config import settings
from ingestion_agent.pipeline.models import ChunkLevel, ChunkTree, HierarchicalChunk, NormalDocument


class DocxChunkStrategy:
    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        paragraphs_meta: list[dict] = doc.metadata.get("paragraphs", [])
        chunks: list[HierarchicalChunk] = []
        seq = 0

        # Group paragraphs by heading boundaries
        sections = _group_by_headings(paragraphs_meta, doc.normal_text)

        for sec_pos, (heading_text, body_paras) in enumerate(sections):
            section_text = (
                heading_text + "\n\n" + "\n\n".join(body_paras)
                if heading_text
                else "\n\n".join(body_paras)
            )
            l1_siblings = _split_l1(section_text, doc.content_hash, seq, sec_pos, "docx")

            for l1_chunk in l1_siblings:
                chunks.append(l1_chunk)
                seq += 1

                prev_l2_sents: list[str] = []
                for para_pos, para_text in enumerate(body_paras):
                    if not para_text.strip():
                        continue
                    overlap = get_overlap_prefix(prev_l2_sents, settings.chunk_overlap_sentences)
                    embed = build_embed_content(overlap, para_text)
                    l2_id = make_chunk_id(doc.content_hash, ChunkLevel.PARAGRAPH, seq)
                    l2_chunk = HierarchicalChunk(
                        id=l2_id,
                        document_id=doc.content_hash,
                        parent_id=l1_chunk.id,
                        level=ChunkLevel.PARAGRAPH,
                        content=para_text,
                        overlap_prefix=overlap,
                        embed_content=embed,
                        position=para_pos,
                        token_count=count_tokens(embed),
                        input_type="docx",
                        metadata={},
                    )
                    chunks.append(l2_chunk)
                    seq += 1

                    sents = split_into_sentences(para_text)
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
                                input_type="docx",
                                metadata={},
                            )
                        )
                        seq += 1
                        prev_s = [sent]

        return ChunkTree(
            document_id=doc.content_hash,
            source_path=doc.source_path,
            input_type="docx",
            chunks=chunks,
        )


def _group_by_headings(paragraphs_meta: list[dict], full_text: str) -> list[tuple[str, list[str]]]:
    """Group paragraph texts into (heading, [body_paragraphs]) tuples."""
    if not paragraphs_meta:
        # No metadata — treat whole text as one section
        paras = [p.strip() for p in re.split(r"\n{2,}", full_text) if p.strip()]
        return [("", paras)]

    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_body: list[str] = []

    for meta in paragraphs_meta:
        if meta.get("is_heading") and meta.get("heading_level", 9) <= 2:
            if current_body or current_heading:
                sections.append((current_heading, current_body))
            current_heading = meta["text"]
            current_body = []
        else:
            current_body.append(meta["text"])

    if current_heading or current_body:
        sections.append((current_heading, current_body))

    return sections if sections else [("", [p["text"] for p in paragraphs_meta])]


def _split_l1(
    section_text: str, doc_hash: str, seq: int, position: int, input_type: str
) -> list[HierarchicalChunk]:
    """Split oversized L1 section into capped sibling chunks."""
    max_tokens = settings.l1_max_tokens
    if count_tokens(section_text) <= max_tokens:
        return [
            HierarchicalChunk(
                id=make_chunk_id(doc_hash, ChunkLevel.SECTION, seq),
                document_id=doc_hash,
                parent_id=None,
                level=ChunkLevel.SECTION,
                content=section_text,
                overlap_prefix=None,
                embed_content=section_text,
                position=position,
                token_count=count_tokens(section_text),
                input_type=input_type,
                metadata={},
            )
        ]

    paras = [p.strip() for p in re.split(r"\n{2,}", section_text) if p.strip()]
    result: list[HierarchicalChunk] = []
    bucket: list[str] = []
    sibling = 0

    for para in paras:
        candidate = "\n\n".join(bucket + [para])
        if count_tokens(candidate) > max_tokens and bucket:
            text = "\n\n".join(bucket)
            result.append(
                HierarchicalChunk(
                    id=make_chunk_id(doc_hash, ChunkLevel.SECTION, seq + sibling),
                    document_id=doc_hash,
                    parent_id=None,
                    level=ChunkLevel.SECTION,
                    content=text,
                    overlap_prefix=None,
                    embed_content=text,
                    position=position + sibling,
                    token_count=count_tokens(text),
                    input_type=input_type,
                    metadata={"sibling_split": True},
                )
            )
            sibling += 1
            bucket = [para]
        else:
            bucket.append(para)

    if bucket:
        text = "\n\n".join(bucket)
        result.append(
            HierarchicalChunk(
                id=make_chunk_id(doc_hash, ChunkLevel.SECTION, seq + sibling),
                document_id=doc_hash,
                parent_id=None,
                level=ChunkLevel.SECTION,
                content=text,
                overlap_prefix=None,
                embed_content=text,
                position=position + sibling,
                token_count=count_tokens(text),
                input_type=input_type,
                metadata={"sibling_split": sibling > 0},
            )
        )
    return result
