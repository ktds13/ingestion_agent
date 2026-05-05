"""
In-memory job registry for async ingestion jobs.

Thread-safe via asyncio.Lock.  Jobs are stored in a plain dict — no
persistence needed for a local-run tool.  If the server restarts, jobs reset.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any


class JobRegistry:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    async def create(self, *, filename: str, original_name: str) -> str:
        """Register a new job and return its ID."""
        job_id = uuid.uuid4().hex
        async with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "filename": original_name,
                "status": "queued",
                "chunks_written": 0,
                "chunks_skipped": 0,
                "duration_ms": 0.0,
                "stage_timings": {},
                "document_id": None,
                "error": None,
            }
        return job_id

    async def update(self, job_id: str, **kwargs: Any) -> None:
        async with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)

    async def get(self, job_id: str) -> dict[str, Any] | None:
        async with self._lock:
            return dict(self._jobs[job_id]) if job_id in self._jobs else None

    async def list_all(self) -> list[dict[str, Any]]:
        async with self._lock:
            return [dict(j) for j in self._jobs.values()]
