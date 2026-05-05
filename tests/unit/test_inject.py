"""
Unit tests for Stage 1 (Inject).
Tests loader routing, hash computation, and error handling.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ingestion_agent.pipeline.stages.inject import run


class TestInjectStage:
    def test_injects_text_file(self, sample_text_path: Path):
        doc = run(sample_text_path)
        assert doc.input_type == "text"
        assert doc.raw_text.strip() != ""
        assert len(doc.content_hash) == 64  # SHA-256 hex

    def test_injects_markdown_file(self, sample_markdown_path: Path):
        doc = run(sample_markdown_path)
        assert doc.input_type == "markdown"
        assert "Introduction" in doc.raw_text

    def test_injects_python_file(self, sample_python_path: Path):
        doc = run(sample_python_path)
        assert doc.input_type == "code"
        assert doc.language_hint == "python"

    def test_content_hash_deterministic(self, sample_text_path: Path):
        doc1 = run(sample_text_path)
        doc2 = run(sample_text_path)
        assert doc1.content_hash == doc2.content_hash

    def test_hash_changes_on_content_change(self, tmp_path: Path):
        p = tmp_path / "test.txt"
        p.write_text("version 1")
        doc1 = run(p)
        p.write_text("version 2")
        doc2 = run(p)
        assert doc1.content_hash != doc2.content_hash

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            run(Path("/nonexistent/path/file.txt"))

    def test_source_path_preserved(self, sample_text_path: Path):
        doc = run(sample_text_path)
        assert doc.source_path == sample_text_path
