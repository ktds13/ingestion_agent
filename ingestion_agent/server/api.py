"""
FastAPI application — ingestion UI server.

Start with:
    uvicorn ingestion_agent.server.api:app --host 0.0.0.0 --port 8080 --reload

Serves:
    GET  /           → static/index.html
    POST /ingest     → queue N upload jobs
    GET  /ingest     → list all jobs
    GET  /ingest/{id}→ poll single job
    GET  /healthz    → liveness probe
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from ingestion_agent.config import settings
from ingestion_agent.query.router import router as query_router
from ingestion_agent.server.jobs import JobRegistry
from ingestion_agent.server.upload import router as ingest_router

# Windows: psycopg3 async requires SelectorEventLoop
if sys.platform == "win32":
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

_STATIC_DIR = Path(__file__).parent.parent.parent / "static"


# ── Lifespan ───────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[server] starting — upload_dir={}", settings.upload_dir)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    app.state.job_registry = JobRegistry()
    yield
    logger.info("[server] shutdown")


# ── App ────────────────────────────────────────────────────────────────────────


app = FastAPI(
    title="Ingestion Agent",
    version="0.1.0",
    description="File ingestion pipeline — Azure OpenAI + pgvector",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest_router)
app.include_router(query_router)

# Serve static files (CSS, JS) at /static/*
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ── Routes ─────────────────────────────────────────────────────────────────────


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(str(_STATIC_DIR / "index.html"))


@app.get("/healthz", tags=["health"])
async def healthz() -> dict:
    return {"status": "ok"}
