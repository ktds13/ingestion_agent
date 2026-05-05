"""
Code Hierarchical Chunking Strategy (tree-sitter AST).

Hierarchy:
  L1 → Entire file (module) — always one L1 per file
  L2 → Top-level class / function / method definitions
  L3 → Inner functions, logical blocks (if/for/try), or line-groups

Overlap (code-specific):
  L2: prepend module-level imports + class/file signature from L1 header
  L3: prepend parent function signature + docstring from L2 header

No L1 token cap for code — whole file = single L1 by design.
"""

from __future__ import annotations

from ingestion_agent.chunking.base import (
    build_embed_content,
    count_tokens,
    make_chunk_id,
)
from ingestion_agent.pipeline.models import ChunkLevel, ChunkTree, HierarchicalChunk, NormalDocument

# tree-sitter node types treated as L2 boundaries per language
_L2_NODE_TYPES = {
    # Python
    "class_definition",
    "function_definition",
    "decorated_definition",
    # JS/TS
    "class_declaration",
    "function_declaration",
    "arrow_function",
    "export_statement",
    "method_definition",
    # Java
    "method_declaration",
    "constructor_declaration",
    # Go
    "function_declaration",
    "method_declaration",
    "type_declaration",
    # Generic
    "function",
}

# L3 boundary node types
_L3_NODE_TYPES = {
    "if_statement",
    "for_statement",
    "while_statement",
    "try_statement",
    "with_statement",
    "match_statement",
    "block",
}

# Import-related node types
_IMPORT_NODE_TYPES = {
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "require_statement",
}


class CodeChunkStrategy:
    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        top_level_nodes: list[dict] = doc.metadata.get("top_level_nodes", [])
        language: str = doc.metadata.get("language", "python")
        source_lines = doc.normal_text.split("\n")
        chunks: list[HierarchicalChunk] = []
        seq = 0

        # ── L1: entire file ────────────────────────────────────────────────────
        l1_id = make_chunk_id(doc.content_hash, ChunkLevel.SECTION, seq)
        l1_content = doc.normal_text
        l1_chunk = HierarchicalChunk(
            id=l1_id,
            document_id=doc.content_hash,
            parent_id=None,
            level=ChunkLevel.SECTION,
            content=l1_content,
            overlap_prefix=None,
            embed_content=l1_content,
            position=0,
            token_count=count_tokens(l1_content),
            input_type="code",
            metadata={"language": language},
        )
        chunks.append(l1_chunk)
        seq += 1

        # Extract import block (used as overlap prefix for all L2 chunks)
        import_lines = _extract_imports(top_level_nodes, source_lines)
        import_block = "\n".join(import_lines).strip()

        # ── L2: top-level classes and functions ────────────────────────────────
        l2_nodes = [n for n in top_level_nodes if n["type"] in _L2_NODE_TYPES]

        for l2_pos, node in enumerate(l2_nodes):
            start = node["start_line"]
            end = node["end_line"]
            node_lines = source_lines[start : end + 1]
            node_text = "\n".join(node_lines)

            # Overlap: imports + class/file signature (first 3 lines of node)
            node_header = "\n".join(node_lines[:3])
            overlap_parts = [p for p in [import_block, node_header] if p]
            l2_overlap = "\n\n".join(overlap_parts) if overlap_parts else None
            l2_embed = build_embed_content(l2_overlap, node_text)

            l2_id = make_chunk_id(doc.content_hash, ChunkLevel.PARAGRAPH, seq)
            l2_chunk = HierarchicalChunk(
                id=l2_id,
                document_id=doc.content_hash,
                parent_id=l1_id,
                level=ChunkLevel.PARAGRAPH,
                content=node_text,
                overlap_prefix=l2_overlap,
                embed_content=l2_embed,
                position=l2_pos,
                token_count=count_tokens(l2_embed),
                input_type="code",
                metadata={
                    "language": language,
                    "node_type": node["type"],
                    "start_line": start,
                    "end_line": end,
                },
            )
            chunks.append(l2_chunk)
            seq += 1

            # ── L3: logical blocks inside this L2 node ─────────────────────────
            l3_blocks = _extract_l3_blocks(node_lines, start)
            func_signature = node_lines[0] if node_lines else ""

            for l3_pos, (block_start, block_end) in enumerate(l3_blocks):
                block_lines = source_lines[block_start : block_end + 1]
                block_text = "\n".join(block_lines)

                # Overlap: parent function signature + docstring (first 2 lines)
                l3_overlap = func_signature.strip() or None
                l3_embed = build_embed_content(l3_overlap, block_text)

                chunks.append(
                    HierarchicalChunk(
                        id=make_chunk_id(doc.content_hash, ChunkLevel.SENTENCE, seq),
                        document_id=doc.content_hash,
                        parent_id=l2_id,
                        level=ChunkLevel.SENTENCE,
                        content=block_text,
                        overlap_prefix=l3_overlap,
                        embed_content=l3_embed,
                        position=l3_pos,
                        token_count=count_tokens(l3_embed),
                        input_type="code",
                        metadata={
                            "language": language,
                            "start_line": block_start,
                            "end_line": block_end,
                        },
                    )
                )
                seq += 1

        # If no top-level nodes detected (AST failed), fall back to line-group chunking
        if len(chunks) == 1:
            chunks.extend(_fallback_line_chunks(doc, l1_id, seq))

        return ChunkTree(
            document_id=doc.content_hash,
            source_path=doc.source_path,
            input_type="code",
            chunks=chunks,
        )


def _extract_imports(nodes: list[dict], source_lines: list[str]) -> list[str]:
    """Collect all import lines from top-level nodes."""
    lines: list[str] = []
    for node in nodes:
        if node["type"] in _IMPORT_NODE_TYPES:
            start = node["start_line"]
            end = node["end_line"]
            lines.extend(source_lines[start : end + 1])
    return lines


def _extract_l3_blocks(node_lines: list[str], node_start: int) -> list[tuple[int, int]]:
    """
    Simple indentation-based L3 block detection.
    Identifies logical blocks (if/for/while/try) by their keyword prefix.
    Returns list of (absolute_start_line, absolute_end_line) tuples.
    """
    BLOCK_KEYWORDS = ("if ", "elif ", "else:", "for ", "while ", "try:", "with ", "match ")
    blocks: list[tuple[int, int]] = []
    i = 0
    while i < len(node_lines):
        stripped = node_lines[i].lstrip()
        if any(stripped.startswith(kw) for kw in BLOCK_KEYWORDS):
            # Find block end: lines with greater indentation
            base_indent = len(node_lines[i]) - len(node_lines[i].lstrip())
            j = i + 1
            while j < len(node_lines):
                if node_lines[j].strip() == "":
                    j += 1
                    continue
                curr_indent = len(node_lines[j]) - len(node_lines[j].lstrip())
                if curr_indent <= base_indent:
                    break
                j += 1
            blocks.append((node_start + i, node_start + j - 1))
            i = j
        else:
            i += 1
    return blocks


def _fallback_line_chunks(
    doc: NormalDocument, l1_id: str, start_seq: int
) -> list[HierarchicalChunk]:
    """
    Fallback: split code into 50-line chunks when AST parsing fails.
    """
    lines = doc.normal_text.split("\n")
    chunks: list[HierarchicalChunk] = []
    seq = start_seq
    chunk_size = 50

    for i in range(0, len(lines), chunk_size):
        block = "\n".join(lines[i : i + chunk_size])
        if not block.strip():
            continue
        chunks.append(
            HierarchicalChunk(
                id=make_chunk_id(doc.content_hash, ChunkLevel.PARAGRAPH, seq),
                document_id=doc.content_hash,
                parent_id=l1_id,
                level=ChunkLevel.PARAGRAPH,
                content=block,
                overlap_prefix=None,
                embed_content=block,
                position=i // chunk_size,
                token_count=count_tokens(block),
                input_type="code",
                metadata={"fallback": True, "start_line": i},
            )
        )
        seq += 1

    return chunks
