"""pytest configuration and shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def sample_markdown_path(tmp_path: Path) -> Path:
    content = """\
# Introduction

This is the first paragraph. It introduces the topic clearly and concisely.

A second paragraph in the introduction with more detail.

## Background

The background explains prior work. References and context are provided.

More background content follows here with additional depth.

## Conclusion

The conclusion summarises the findings and proposes next steps.
"""
    p = tmp_path / "sample.md"
    p.write_text(content, encoding="utf-8")
    return p


@pytest.fixture
def sample_text_path(tmp_path: Path) -> Path:
    content = """\
First section of the document.

Another paragraph in the first section.



Second section starts after triple blank line.

A paragraph in the second section.
"""
    p = tmp_path / "sample.txt"
    p.write_text(content, encoding="utf-8")
    return p


@pytest.fixture
def sample_python_path(tmp_path: Path) -> Path:
    content = '''\
"""Module docstring."""
import os
import sys


class Greeter:
    """Greets users."""

    def greet(self, name: str) -> str:
        if not name:
            return "Hello, world!"
        return f"Hello, {name}!"


def main() -> None:
    greeter = Greeter()
    for name in ["Alice", "Bob"]:
        print(greeter.greet(name))
'''
    p = tmp_path / "sample.py"
    p.write_text(content, encoding="utf-8")
    return p
