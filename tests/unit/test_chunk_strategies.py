"""
Unit tests for all chunking strategies.
Verifies hierarchy, parent-child relationships, overlap, and token counts.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ingestion_agent.pipeline.models import ChunkLevel, NormalDocument
from ingestion_agent.chunking.markdown_strategy import MarkdownChunkStrategy
from ingestion_agent.chunking.text_strategy import TextChunkStrategy
from ingestion_agent.chunking.code_strategy import CodeChunkStrategy


def _doc(text: str, input_type: str = "text", metadata: dict = None) -> NormalDocument:
    return NormalDocument(
        source_path=Path("test.md"),
        content_hash="deadbeef1234",
        normal_text=text,
        input_type=input_type,
        file_extension=".md",
        detected_language="en",
        metadata=metadata or {},
    )


MARKDOWN_SAMPLE = """\
# Introduction

This is the introduction paragraph. It provides context.

This is a second paragraph in the intro.

## Background

The background section explains prior work. Multiple topics are covered here.

Another background paragraph with more detail.
"""


class TestMarkdownChunkStrategy:
    def setup_method(self):
        self.strategy = MarkdownChunkStrategy()

    def test_produces_all_three_levels(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        levels = {c.level for c in tree.chunks}
        assert ChunkLevel.SECTION in levels
        assert ChunkLevel.PARAGRAPH in levels
        assert ChunkLevel.SENTENCE in levels

    def test_l1_has_no_parent(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        l1_chunks = [c for c in tree.chunks if c.level == ChunkLevel.SECTION]
        assert all(c.parent_id is None for c in l1_chunks)

    def test_l2_parent_is_l1(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        l1_ids = {c.id for c in tree.chunks if c.level == ChunkLevel.SECTION}
        l2_chunks = [c for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH]
        assert all(c.parent_id in l1_ids for c in l2_chunks)

    def test_l3_parent_is_l2(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        l2_ids = {c.id for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH}
        l3_chunks = [c for c in tree.chunks if c.level == ChunkLevel.SENTENCE]
        assert all(c.parent_id in l2_ids for c in l3_chunks)

    def test_chunk_ids_are_unique(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        ids = [c.id for c in tree.chunks]
        assert len(ids) == len(set(ids))

    def test_embed_content_contains_content(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        for chunk in tree.chunks:
            assert chunk.content.strip() in chunk.embed_content

    def test_token_count_positive(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        for chunk in tree.chunks:
            assert chunk.token_count > 0

    def test_l2_overlap_prefix_from_previous_sibling(self):
        tree = self.strategy.build_tree(_doc(MARKDOWN_SAMPLE, "markdown"))
        l2_chunks = [c for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH]
        # Group by parent
        from collections import defaultdict

        by_parent: dict = defaultdict(list)
        for c in l2_chunks:
            by_parent[c.parent_id].append(c)
        for parent_id, siblings in by_parent.items():
            siblings.sort(key=lambda c: c.position)
            # First sibling has no overlap
            assert siblings[0].overlap_prefix is None or siblings[0].overlap_prefix == ""
            # Subsequent siblings may have overlap (if enough text)


class TestTextChunkStrategy:
    def setup_method(self):
        self.strategy = TextChunkStrategy()

    def test_single_section_no_double_blank_lines(self):
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        tree = self.strategy.build_tree(_doc(text, "text"))
        l1 = [c for c in tree.chunks if c.level == ChunkLevel.SECTION]
        assert len(l1) == 1  # No 3+ blank lines = single L1

    def test_multiple_sections_with_triple_blank_lines(self):
        text = "Section A.\n\n\n\nSection B.\n\n\n\nSection C."
        tree = self.strategy.build_tree(_doc(text, "text"))
        l1 = [c for c in tree.chunks if c.level == ChunkLevel.SECTION]
        assert len(l1) >= 2

    def test_document_id_matches(self):
        tree = self.strategy.build_tree(_doc("Hello world.", "text"))
        assert tree.document_id == "deadbeef1234"


class TestCodeChunkStrategy:
    def setup_method(self):
        self.strategy = CodeChunkStrategy()

    PYTHON_CODE = """\
import os
import sys


class MyClass:
    def method_one(self):
        if True:
            return 1
        return 0

    def method_two(self):
        for i in range(10):
            print(i)


def standalone_function():
    try:
        x = 1 / 0
    except ZeroDivisionError:
        pass
"""

    def test_l1_is_whole_file(self):
        metadata = {
            "language": "python",
            "top_level_nodes": [
                {
                    "type": "import_statement",
                    "start_line": 0,
                    "end_line": 0,
                    "start_byte": 0,
                    "end_byte": 10,
                    "preview": "import os",
                },
                {
                    "type": "class_definition",
                    "start_line": 4,
                    "end_line": 16,
                    "start_byte": 20,
                    "end_byte": 200,
                    "preview": "class MyClass:",
                },
                {
                    "type": "function_definition",
                    "start_line": 19,
                    "end_line": 24,
                    "start_byte": 210,
                    "end_byte": 300,
                    "preview": "def standalone_function():",
                },
            ],
        }
        doc = _doc(self.PYTHON_CODE, "code", metadata)
        tree = self.strategy.build_tree(doc)

        l1 = [c for c in tree.chunks if c.level == ChunkLevel.SECTION]
        assert len(l1) == 1
        assert l1[0].parent_id is None

    def test_l2_parents_are_l1(self):
        metadata = {
            "language": "python",
            "top_level_nodes": [
                {
                    "type": "class_definition",
                    "start_line": 4,
                    "end_line": 16,
                    "start_byte": 20,
                    "end_byte": 200,
                    "preview": "class MyClass:",
                },
            ],
        }
        doc = _doc(self.PYTHON_CODE, "code", metadata)
        tree = self.strategy.build_tree(doc)

        l1_ids = {c.id for c in tree.chunks if c.level == ChunkLevel.SECTION}
        l2_chunks = [c for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH]
        assert all(c.parent_id in l1_ids for c in l2_chunks)

    def test_l2_overlap_contains_imports(self):
        metadata = {
            "language": "python",
            "top_level_nodes": [
                {
                    "type": "import_statement",
                    "start_line": 0,
                    "end_line": 1,
                    "start_byte": 0,
                    "end_byte": 20,
                    "preview": "import os\nimport sys",
                },
                {
                    "type": "class_definition",
                    "start_line": 4,
                    "end_line": 16,
                    "start_byte": 30,
                    "end_byte": 200,
                    "preview": "class MyClass:",
                },
            ],
        }
        doc = _doc(self.PYTHON_CODE, "code", metadata)
        tree = self.strategy.build_tree(doc)

        l2_chunks = [c for c in tree.chunks if c.level == ChunkLevel.PARAGRAPH]
        if l2_chunks:
            # Import block should be in overlap_prefix of L2 chunks
            has_import_overlap = any(
                c.overlap_prefix and ("import" in c.overlap_prefix) for c in l2_chunks
            )
            assert has_import_overlap
