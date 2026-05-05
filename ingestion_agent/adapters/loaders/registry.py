"""
Loader registry — maps file extensions to input_type labels.
Each loader produces raw text + metadata for Stage 1 (Inject).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class DocumentLoader(Protocol):
    """Every loader must implement load()."""

    def load(self, path: Path) -> tuple[str, dict]:
        """Return (raw_text, metadata_dict)."""
        ...


# Extension → (input_type, loader_class_path)
EXTENSION_TO_TYPE: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "docx",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".txt": "text",
    ".rst": "text",
    ".csv": "text",
    ".py": "code",
    ".ts": "code",
    ".tsx": "code",
    ".js": "code",
    ".jsx": "code",
    ".java": "code",
    ".go": "code",
    ".rs": "code",
    ".cpp": "code",
    ".c": "code",
    ".cs": "code",
    ".rb": "code",
    ".php": "code",
    ".swift": "code",
    ".kt": "code",
    ".scala": "code",
    ".sh": "code",
    ".yaml": "text",
    ".yml": "text",
    ".json": "text",
    ".xml": "text",
    ".toml": "text",
}

LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "c_sharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".sh": "bash",
}


def resolve_input_type(path: Path) -> str:
    """Return the normalised input_type string for a given file path."""
    return EXTENSION_TO_TYPE.get(path.suffix.lower(), "text")


def resolve_language(path: Path) -> str | None:
    """Return the tree-sitter language name for code files, or None."""
    return LANGUAGE_MAP.get(path.suffix.lower())
