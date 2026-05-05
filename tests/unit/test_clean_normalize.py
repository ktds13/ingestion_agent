"""
Unit tests for Stage 2 (Clean) and Stage 3 (Normalize).
No external dependencies — purely regex/unicode logic.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ingestion_agent.pipeline.models import CleanDocument, RawDocument
from ingestion_agent.pipeline.stages import clean, normalize


def _raw(text: str, input_type: str = "text") -> RawDocument:
    return RawDocument(
        source_path=Path("test.txt"),
        content_hash="abc123",
        raw_text=text,
        input_type=input_type,
        file_extension=".txt",
    )


def _clean_doc(text: str, input_type: str = "text") -> CleanDocument:
    return CleanDocument(
        source_path=Path("test.txt"),
        content_hash="abc123",
        clean_text=text,
        input_type=input_type,
        file_extension=".txt",
    )


class TestCleanStage:
    def test_strips_html_tags(self):
        doc = _raw("<p>Hello <b>world</b></p>")
        result = clean.run(doc)
        assert "<" not in result.clean_text
        assert "Hello" in result.clean_text
        assert "world" in result.clean_text

    def test_strips_html_entities(self):
        doc = _raw("Hello &amp; world &lt;test&gt;")
        result = clean.run(doc)
        assert "&amp;" not in result.clean_text
        assert "Hello" in result.clean_text

    def test_removes_page_numbers(self):
        doc = _raw("Introduction\n\nPage 1 of 10\n\nContent here")
        result = clean.run(doc)
        assert "Page 1 of 10" not in result.clean_text
        assert "Content here" in result.clean_text

    def test_removes_zero_width_chars(self):
        doc = _raw("Hello\u200bWorld")  # zero-width space
        result = clean.run(doc)
        assert "\u200b" not in result.clean_text
        assert "HelloWorld" in result.clean_text

    def test_deduplicates_paragraphs(self):
        repeated = "This is a repeated paragraph."
        doc = _raw(f"{repeated}\n\n{repeated}\n\nUnique content.")
        result = clean.run(doc)
        assert result.clean_text.count(repeated) == 1

    def test_collapses_excess_blank_lines(self):
        doc = _raw("Para 1\n\n\n\n\n\nPara 2")
        result = clean.run(doc)
        assert "\n\n\n\n" not in result.clean_text

    def test_preserves_content_hash(self):
        doc = _raw("Hello world")
        result = clean.run(doc)
        assert result.content_hash == doc.content_hash

    def test_empty_text(self):
        doc = _raw("")
        result = clean.run(doc)
        assert result.clean_text == ""


class TestNormalizeStage:
    def test_unicode_nfc(self):
        # NFD form: e + combining accent
        nfd = "caf\u0065\u0301"  # café in NFD
        doc = _clean_doc(nfd)
        result = normalize.run(doc)
        assert "\u0301" not in result.normal_text  # combining accent gone

    def test_smart_quotes_to_ascii(self):
        doc = _clean_doc("\u201cHello\u201d and \u2018world\u2019")
        result = normalize.run(doc)
        assert "\u201c" not in result.normal_text
        assert '"Hello"' in result.normal_text

    def test_em_dash_normalized(self):
        doc = _clean_doc("word\u2014word")
        result = normalize.run(doc)
        assert "\u2014" not in result.normal_text
        assert "--" in result.normal_text

    def test_crlf_normalized(self):
        doc = _clean_doc("line1\r\nline2\r\nline3")
        result = normalize.run(doc)
        assert "\r" not in result.normal_text

    def test_language_detection_english(self):
        doc = _clean_doc(
            "The quick brown fox jumps over the lazy dog. "
            "This is a standard English sentence used for testing purposes."
        )
        result = normalize.run(doc)
        assert result.detected_language == "en"

    def test_code_skips_language_detection(self):
        doc = _clean_doc("def foo():\n    return 42\n", input_type="code")
        result = normalize.run(doc)
        assert result.detected_language == "code"

    def test_preserves_code_indentation(self):
        code = "def foo():\n    x = 1\n    return x"
        doc = _clean_doc(code, input_type="code")
        result = normalize.run(doc)
        assert "    x = 1" in result.normal_text

    def test_unknown_language_short_text(self):
        doc = _clean_doc("Hi")
        result = normalize.run(doc)
        assert result.detected_language == "unknown"
