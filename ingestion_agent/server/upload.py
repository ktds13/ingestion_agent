"""
Upload router — handles multi-file uploads and async ingestion job tracking.

Endpoints:
    POST /ingest              — accept 1-N files, queue ingestion jobs
    GET  /ingest/{job_id}     — poll a single job's status
    GET  /ingest              — list all jobs (most-recent first)
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, UploadFile
from loguru import logger

from ingestion_agent.config import settings
from ingestion_agent.pipeline.runner import PipelineRunner
from ingestion_agent.server.jobs import JobRegistry

# Mirrors SUPPORTED_EXTENSIONS in main.py
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".txt",
    ".rst",
    ".csv",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".java",
    ".go",
    ".rs",
    ".cpp",
    ".c",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".sh",
    ".yaml",
    ".yml",
    ".json",
    ".xml",
    ".toml",
}

router = APIRouter(prefix="/ingest", tags=["ingest"])


# ── Background task ────────────────────────────────────────────────────────────


async def _run_ingestion(job_id: str, file_path: Path, registry: JobRegistry) -> None:
    """Run PipelineRunner in a thread pool executor and update job state."""
    await registry.update(job_id, status="running")
    loop = asyncio.get_event_loop()
    try:
        receipt = await loop.run_in_executor(
            None,
            lambda: PipelineRunner().run(file_path),
        )
        terminal = (
            receipt.status if receipt.status in ("ingested", "skipped", "updated") else "ingested"
        )
        await registry.update(
            job_id,
            status=terminal,
            document_id=receipt.document_id,
            chunks_written=receipt.chunks_written,
            chunks_skipped=receipt.chunks_skipped,
            duration_ms=round(receipt.duration_ms),
            stage_timings={k: round(v) for k, v in receipt.stage_timings.items()},
            error=receipt.error,
        )
        logger.info(f"[upload] job={job_id} status={terminal} chunks={receipt.chunks_written}")
    except Exception as exc:
        logger.exception(f"[upload] job={job_id} failed: {exc}")
        await registry.update(job_id, status="error", error=str(exc))
    finally:
        # Clean up temp file
        try:
            file_path.unlink(missing_ok=True)
        except Exception:
            pass


# ── Endpoints ──────────────────────────────────────────────────────────────────


@router.post("", status_code=202)
async def upload_files(
    files: list[UploadFile],
    background_tasks: BackgroundTasks,
    request: Request,
) -> list[dict[str, Any]]:
    """
    Accept one or more file uploads, save them, and queue an ingestion job per file.
    Returns 202 with a list of {job_id, filename, status}.
    """
    registry: JobRegistry = request.app.state.job_registry

    if not files:
        raise HTTPException(status_code=422, detail="No files provided.")

    results: list[dict[str, Any]] = []

    for file in files:
        original_name = file.filename or "unknown"
        suffix = Path(original_name).suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            results.append(
                {
                    "job_id": None,
                    "filename": original_name,
                    "status": "rejected",
                    "error": f"Unsupported file type '{suffix}'.",
                }
            )
            continue

        data = await file.read()

        if len(data) > settings.upload_max_bytes:
            mb = settings.upload_max_bytes // (1024 * 1024)
            results.append(
                {
                    "job_id": None,
                    "filename": original_name,
                    "status": "rejected",
                    "error": f"File exceeds {mb} MB limit.",
                }
            )
            continue

        # Save with UUID prefix to avoid name collisions
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = settings.upload_dir / f"{uuid.uuid4().hex}{suffix}"
        dest.write_bytes(data)

        job_id = await registry.create(filename=dest.name, original_name=original_name)
        background_tasks.add_task(_run_ingestion, job_id, dest, registry)

        results.append({"job_id": job_id, "filename": original_name, "status": "queued"})
        logger.info(f"[upload] queued job={job_id} file={original_name}")

    return results


@router.get("")
async def list_jobs(request: Request) -> list[dict[str, Any]]:
    """Return all jobs, most-recent first (by insertion order, reversed)."""
    registry: JobRegistry = request.app.state.job_registry
    jobs = await registry.list_all()
    return list(reversed(jobs))


@router.get("/{job_id}")
async def get_job(job_id: str, request: Request) -> dict[str, Any]:
    """Return current state of a single ingestion job."""
    registry: JobRegistry = request.app.state.job_registry
    record = await registry.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return record
