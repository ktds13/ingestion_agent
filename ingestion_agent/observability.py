"""
Observability — structured logging setup with loguru.
Configure this once at application startup (called from main.py).
"""

from __future__ import annotations

import sys
import time

from loguru import logger


def configure_logging(verbose: bool = False) -> None:
    """
    Set up loguru with structured, levelled output.
    - Production: INFO level, JSON-like format
    - Verbose: DEBUG level with full location info
    """
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>"
    )
    logger.add(sys.stderr, level=level, format=fmt, colorize=True)


class StageTimer:
    """Context manager for timing a named stage."""

    def __init__(self, stage_name: str) -> None:
        self.stage_name = stage_name
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
        logger.debug(f"[{self.stage_name}] completed in {self.elapsed_ms:.1f}ms")
