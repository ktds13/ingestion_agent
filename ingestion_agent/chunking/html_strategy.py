"""
HTML Hierarchical Chunking Strategy.

trafilatura already strips boilerplate. The extracted text is then
split using heading markers (lines with ALL CAPS or lines that were
originally <h1>-<h3> tags, preserved as "# Title" by trafilatura's
formatting option).

Hierarchy:
  L1 → lines matching Markdown-style headings (# / ##) in extracted text
  L2 → blank-line separated paragraphs
  L3 → sentences

Overlap: same rules as Markdown strategy.
L1 cap: 2048 tokens.
"""

from __future__ import annotations

from ingestion_agent.chunking.markdown_strategy import MarkdownChunkStrategy
from ingestion_agent.pipeline.models import ChunkTree, NormalDocument


class HTMLChunkStrategy:
    """
    Reuses MarkdownChunkStrategy because trafilatura's include_formatting=True
    outputs heading markers as Markdown-style # prefixes.
    The only difference is the input_type label.
    """

    def __init__(self) -> None:
        self._md_strategy = MarkdownChunkStrategy()

    def build_tree(self, doc: NormalDocument) -> ChunkTree:
        tree = self._md_strategy.build_tree(doc)
        # Relabel input_type to "html"
        relabeled = [chunk.model_copy(update={"input_type": "html"}) for chunk in tree.chunks]
        return tree.model_copy(update={"input_type": "html", "chunks": relabeled})
