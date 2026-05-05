"""
Code loader using tree-sitter for AST-aware extraction.
Produces raw source text + AST node metadata for the code chunking strategy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tree_sitter_languages import get_language, get_parser

from ingestion_agent.adapters.loaders.registry import LANGUAGE_MAP


class CodeLoader:
    """
    Loads source code files and parses AST structure via tree-sitter.
    Stores top-level node positions (class, function, import blocks) in metadata
    so the code chunking strategy can split at syntactic boundaries.
    """

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        source = path.read_bytes()
        text = source.decode("utf-8", errors="replace")
        language_name = LANGUAGE_MAP.get(path.suffix.lower(), "python")

        try:
            language = get_language(language_name)
            parser = get_parser(language_name)
            tree = parser.parse(source)
            nodes = _extract_top_level_nodes(tree.root_node, text)
        except Exception:
            # Gracefully degrade if tree-sitter fails
            nodes = []

        metadata: dict[str, Any] = {
            "language": language_name,
            "line_count": text.count("\n") + 1,
            "top_level_nodes": nodes,
        }
        return text, metadata


def _extract_top_level_nodes(root, source: str) -> list[dict[str, Any]]:
    """
    Walk the AST root and collect top-level structural nodes:
    classes, functions, methods, import blocks.
    """
    TARGET_TYPES = {
        # Python
        "class_definition",
        "function_definition",
        # JS/TS
        "class_declaration",
        "function_declaration",
        "export_statement",
        "lexical_declaration",
        # Java
        "class_declaration",
        "method_declaration",
        # Go
        "function_declaration",
        "type_declaration",
        # Generic
        "import_statement",
        "import_declaration",
    }

    nodes: list[dict[str, Any]] = []
    for child in root.children:
        if child.type in TARGET_TYPES:
            start_line = child.start_point[0]
            end_line = child.end_point[0]
            snippet_lines = source.split("\n")[start_line : start_line + 3]
            nodes.append(
                {
                    "type": child.type,
                    "start_line": start_line,
                    "end_line": end_line,
                    "start_byte": child.start_byte,
                    "end_byte": child.end_byte,
                    "preview": " ".join(snippet_lines).strip()[:120],
                }
            )
    return nodes
