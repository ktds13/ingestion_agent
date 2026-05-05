# Ingestion Agent

A production-quality LlamaIndex-based hierarchical document ingestion pipeline powered by **Azure OpenAI** and **pgvector**.

```
Inject → Clean → Normalize → Chunk → Enrich → Embed → Store
```

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Pipeline Stages](#pipeline-stages)
- [Chunking Strategy](#chunking-strategy)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Running the UI](#running-the-ui)
- [Usage](#usage)
- [Database Schema](#database-schema)
- [Configuration Reference](#configuration-reference)
- [Running Tests](#running-tests)
- [Extending the Pipeline](#extending-the-pipeline)

---

## Overview

The ingestion agent processes documents of any type through a 7-stage pipeline, producing hierarchically structured, enriched, and embedded chunks stored in a PostgreSQL pgvector database.

**Key design principles:**

- **Typed contracts** — Pydantic v2 frozen models between every stage; no silent mutations
- **Hierarchical chunking** — L1 (section) → L2 (paragraph/function) → L3 (sentence/block) with parent-child FK relationships
- **Type-aware splitting** — each file type has its own chunking strategy (PDF, DOCX, Markdown, HTML, plain text, code)
- **Semantic overlap** — sentence-boundary overlap stored separately from content; embedding uses `overlap_prefix + content`
- **Context-aware enrichment** — L2 chunks are enriched with their parent L1 summary injected into the prompt
- **Content-hash deduplication** — re-ingesting an unchanged file is a no-op

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI (typer + rich)                        │
│              main.py: ingest | status | migrate                  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                    PipelineRunner
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
    ┌─────▼──────┐   ┌──────▼──────┐   ┌─────▼──────┐
    │   Inject   │   │    Clean    │   │  Normalize  │
    │ loader per │   │ HTML strip  │   │ Unicode NFC │
    │ file type  │   │ boilerplate │   │ lang detect │
    └─────┬──────┘   └──────┬──────┘   └─────┬──────┘
          │                 │                 │
          └─────────────────┼─────────────────┘
                            │
                   ┌────────▼────────┐
                   │      Chunk      │
                   │ Type-aware hier.│
                   │ L1 → L2 → L3   │
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │     Enrich      │
                   │ GPT-4.1-mini    │
                   │ L1+L2 only      │
                   │ async, batched  │
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │      Embed      │
                   │ text-embed-3-sm │
                   │ batched, retry  │
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │      Store      │
                   │ pgvector upsert │
                   │ hash dedup      │
                   │ parent-child FK │
                   └─────────────────┘
```

---

## Pipeline Stages

### Stage 1 — Inject
Routes the file to the correct loader based on its extension. Computes SHA-256 of raw bytes (used for deduplication). Produces a `RawDocument` with raw text and loader-specific metadata.

**Supported loaders:**

| Extension | Loader | Notes |
|-----------|--------|-------|
| `.pdf` | `pdfplumber` | Preserves font-size metadata for heading detection |
| `.docx` | `python-docx` | Preserves `Heading 1/2/3` paragraph styles |
| `.md`, `.markdown` | plain read | Heading positions extracted via regex |
| `.html`, `.htm` | `trafilatura` | Strips boilerplate, navigation, ads |
| `.txt`, `.rst`, `.csv`, `.yaml`, etc. | plain read | Minimal metadata |
| `.py`, `.ts`, `.js`, `.java`, `.go`, `.rs`, etc. | `tree-sitter` | AST top-level nodes extracted |

### Stage 2 — Clean
Removes noise without touching semantics:
- HTML tags and entities
- Page number patterns (`Page 1 of 10`, `- 1 -`)
- Zero-width and control characters
- Boilerplate lines (copyright, URLs, TOC markers)
- Duplicate paragraphs (fingerprint deduplication)
- Excess blank lines

### Stage 3 — Normalize
Standardises text encoding and format:
- Unicode NFC normalization
- Smart quotes / em-dash → ASCII equivalents
- Windows CRLF → LF
- Inline whitespace collapse
- Language detection (`langdetect` → ISO 639-1 code stored in metadata)
- Code files: indentation preserved, language detection skipped

### Stage 4 — Chunk
Routes to the correct `ChunkStrategy` based on `input_type`. Produces a `ChunkTree` with L1/L2/L3 `HierarchicalChunk` nodes. See [Chunking Strategy](#chunking-strategy) below.

### Stage 5 — Enrich
Calls GPT-4.1-mini (Azure OpenAI) via `instructor` for structured output:

```python
class ChunkEnrichment(BaseModel):
    summary:  str         # 1-3 sentence abstractive summary
    keywords: list[str]   # up to 10 domain keywords
    entities: list[Entity]# named entities with type labels
    topics:   list[str]   # 2-5 high-level topic tags
```

- **L1** — enriched independently
- **L2** — enriched with parent L1 summary injected into the prompt
- **L3** — no LLM call; inherits keywords and entities from parent L2
- Concurrent via `asyncio.Semaphore` (default: 5 parallel calls)

### Stage 6 — Embed
Calls Azure OpenAI `text-embedding-3-small` (1536 dims):
- Batches of 100 chunks per API call
- Embeds `embed_content` = `overlap_prefix + content`
- Exponential backoff retry via `tenacity` (3 attempts, 2× multiplier)

### Stage 7 — Store
Writes to PostgreSQL + pgvector:
1. Hash check — skip / cascade-delete / fresh insert
2. Upsert `documents` row
3. Bulk upsert `chunks` in L1→L2→L3 order (respects FK constraint)
4. `ON CONFLICT DO UPDATE` — safe for re-runs

---

## Chunking Strategy

### Hierarchy

```
Document
└── L1 (Section)         ← heading / class / file
    └── L2 (Paragraph)   ← paragraph / function
        └── L3 (Sentence)← sentence / logical block
```

### Strategy per input type

| Type | L1 | L2 | L3 | Overlap |
|------|----|----|-----|---------|
| **PDF** | Font-size + bold heuristic | Paragraph blocks | `spaCy`-style sentence split | L2/L3: last sentence of previous sibling |
| **DOCX** | `Heading 1/2` styles | `Normal` paragraphs | Sentences | L2/L3: last sentence of previous sibling |
| **Markdown** | `#` and `##` headings | Blank-line paragraphs | Sentences | L2/L3: last sentence of previous sibling |
| **HTML** | `<h1>`/`<h2>` (via trafilatura) | `<p>` blocks | Sentences | L2/L3: last sentence of previous sibling |
| **Text** | 3+ blank lines | 2 blank lines | Sentences | L2/L3: last sentence of previous sibling |
| **Code** | Entire file | Class / top-level function | Inner function / logical block | L2: imports + class signature; L3: parent func signature |

### Overlap design

Overlap text is **not duplicated in the database**:

```
chunk.content        = "The model was trained on..."          ← stored in DB
chunk.overlap_prefix = "Previous context sentence."           ← stored separately
chunk.embed_content  = overlap_prefix + "\n\n" + content      ← used for embedding only
```

### L1 token cap

L1 sections exceeding **2048 tokens** are split into sibling L1 chunks at paragraph boundaries. This prevents oversized embeddings while preserving semantic coherence.

---

## Project Structure

```
ingestion_agent/
│
├── main.py                          # CLI: ingest | status | migrate
├── config.py                        # pydantic-settings, Azure OpenAI + DB config
├── observability.py                 # loguru structured logging
├── pyproject.toml                   # dependencies, tool config
├── .env                             # your secrets (not committed)
├── .env.example                     # template
├── AGENT.md                         # OpenCode agent instructions
│
├── static/                          # HTML UI assets (served at GET /)
│   ├── index.html                   # Single-page upload UI
│   ├── style.css                    # Dark-theme styles
│   └── app.js                       # Upload logic + polling
│
├── ingestion_agent/
│   ├── server/                      # FastAPI HTTP server
│   │   ├── api.py                   # App factory, lifespan, static mount
│   │   ├── upload.py                # POST /ingest, GET /ingest, GET /ingest/{id}
│   │   └── jobs.py                  # In-memory async JobRegistry
│   │
│   ├── pipeline/
│   │   ├── models.py                # Pydantic v2 stage contracts (frozen)
│   │   ├── runner.py                # PipelineRunner orchestrator
│   │   └── stages/
│   │       ├── inject.py            # Stage 1
│   │       ├── clean.py             # Stage 2
│   │       ├── normalize.py         # Stage 3
│   │       ├── chunk.py             # Stage 4
│   │       ├── enrich.py            # Stage 5 (Azure GPT-4.1-mini)
│   │       ├── embed.py             # Stage 6 (Azure text-embedding-3-small)
│   │       └── store.py             # Stage 7 (pgvector)
│   │
│   ├── adapters/
│   │   ├── loaders/                 # One loader per file type
│   │   └── storage/pgvector.py      # psycopg3 + pgvector upsert
│   │
│   ├── chunking/                    # ChunkStrategy per input_type
│   └── migrations/001_initial.sql   # DB schema
│
└── tests/
    ├── conftest.py
    └── unit/
        ├── test_inject.py
        ├── test_clean_normalize.py
        └── test_chunk_strategies.py
```

---

## Setup

### Prerequisites

- Python 3.11+
- PostgreSQL 15+ with the `pgvector` extension
- Azure OpenAI resource with:
  - A chat deployment (e.g. `gpt-4.1-mini`)
  - An embedding deployment (e.g. `text-embedding-3-small`)

### 1. Start Postgres

```bash
# Using Docker (recommended)
docker compose up -d

# Or use an existing PostgreSQL instance with pgvector installed
```

### 2. Install dependencies

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_API_VERSION=2024-10-01-preview
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4.1-mini
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small

DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ingestion
```

### 4. Apply schema migrations

```bash
python -m ingestion_agent.main migrate
# or: make migrate
```

---

## Running the UI

The ingestion agent ships with a built-in web UI served by a minimal FastAPI server.

### 1. Install API dependencies

```bash
pip install -e ".[dev,api]"
# or: make install
```

### 2. Start the server

```bash
make server
# or: uvicorn ingestion_agent.server.api:app --host 0.0.0.0 --port 8080 --reload
```

Open **http://localhost:8080** in your browser.

### What the UI does

- **Drag and drop** one or more files onto the drop zone, or click to browse
- All supported file types are accepted (`.pdf`, `.docx`, `.md`, `.html`, `.txt`, `.py`, `.ts`, `.go`, `.rs`, and more — see the tag list in the UI)
- Each file is uploaded in parallel and immediately assigned a job row in the results table
- The UI polls each job every 1.5 s, updating the row in-place until ingestion completes
- On completion each row shows: status badge, document ID (content hash prefix), chunk count, total duration, and a per-stage timing breakdown

### API endpoints (also available via http://localhost:8080/api/docs)

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Serves the HTML UI |
| `POST` | `/ingest` | Upload N files; returns `[{job_id, filename, status}]` with HTTP 202 |
| `GET`  | `/ingest/{job_id}` | Poll a single job's current state |
| `GET`  | `/ingest` | List all jobs (newest first) |
| `GET`  | `/healthz` | Liveness probe |

### Environment variables (optional overrides)

| Variable | Default | Description |
|----------|---------|-------------|
| `UPLOAD_DIR` | `./uploads` | Where uploaded files are temporarily saved |
| `UPLOAD_MAX_BYTES` | `52428800` (50 MB) | Maximum file size |
| `ALLOWED_ORIGINS` | `["http://localhost:3000","http://localhost:8080"]` | CORS origins |

---

## Usage

```bash
# Ingest a single file
python -m ingestion_agent.main ingest path/to/document.pdf

# Ingest an entire directory (all supported types)
python -m ingestion_agent.main ingest ./docs --recursive

# Dry-run: runs all stages but skips Embed and Store (no API calls, no DB writes)
python -m ingestion_agent.main ingest doc.pdf --dry-run

# Force re-ingest even if the file content has not changed
python -m ingestion_agent.main ingest doc.pdf --force

# Stop after a specific stage (useful for debugging)
python -m ingestion_agent.main ingest doc.pdf --until-stage chunk

# Enable debug-level logging
python -m ingestion_agent.main ingest doc.pdf --verbose

# Show database statistics
python -m ingestion_agent.main status

# Apply schema migration
python -m ingestion_agent.main migrate
```

### Example output

```
Ingestion Agent — 3 file(s) to process

[1/3] report.pdf       ingested | chunks=142 | 8320ms
[2/3] README.md        ingested | chunks=27  | 1240ms
[3/3] main.py          ingested | chunks=18  | 890ms

┌──────────────────────────────────────────────────────┐
│                   Ingestion Summary                   │
├────────────┬──────────┬────────┬────────────────────┤
│ File       │  Status  │ Chunks │ Time (ms)          │
├────────────┼──────────┼────────┼────────────────────┤
│ report.pdf │ ingested │    142 │ 8320               │
│ README.md  │ ingested │     27 │ 1240               │
│ main.py    │ ingested │     18 │  890               │
└────────────┴──────────┴────────┴────────────────────┘
```

---

## Database Schema

### `documents`

| Column | Type | Description |
|--------|------|-------------|
| `id` | `UUID` | Primary key |
| `source_path` | `TEXT UNIQUE` | Absolute or relative path to source file |
| `content_hash` | `CHAR(64)` | SHA-256 of raw file bytes |
| `input_type` | `TEXT` | `pdf` \| `docx` \| `markdown` \| `html` \| `text` \| `code` |
| `ingested_at` | `TIMESTAMPTZ` | Timestamp of last successful ingestion |
| `metadata` | `JSONB` | Loader-specific metadata |

### `chunks`

| Column | Type | Description |
|--------|------|-------------|
| `id` | `TEXT` | `{doc_hash}:{level}:{seq}` — deterministic, stable |
| `document_id` | `UUID` | FK → `documents.id` (CASCADE DELETE) |
| `parent_id` | `TEXT` | FK → `chunks.id` — `NULL` for L1 roots |
| `level` | `SMALLINT` | `1`=Section, `2`=Paragraph, `3`=Sentence |
| `content` | `TEXT` | Clean chunk text (no overlap) |
| `overlap_prefix` | `TEXT` | Trailing sentences from previous sibling |
| `summary` | `TEXT` | LLM-generated summary (L1 + L2 only) |
| `keywords` | `TEXT[]` | Up to 10 extracted keywords |
| `entities` | `JSONB` | Named entities with type labels |
| `topics` | `TEXT[]` | High-level topic tags |
| `embedding` | `VECTOR(1536)` | `text-embedding-3-small` embedding of `embed_content` |
| `token_count` | `INT` | tiktoken count of `embed_content` |
| `position` | `INT` | Ordering within parent |
| `metadata` | `JSONB` | Strategy-specific metadata |

### Indexes

| Index | Type | Purpose |
|-------|------|---------|
| `idx_chunks_embedding_hnsw` | HNSW | Fast ANN vector search |
| `idx_chunks_document_id` | B-tree | Fetch all chunks for a document |
| `idx_chunks_parent_id` | B-tree | Walk parent-child tree |
| `idx_chunks_level` | B-tree | Filter by hierarchy level |
| `idx_chunks_keywords` | GIN | Full-text keyword search |
| `idx_chunks_topics` | GIN | Topic filtering |

### Useful views

```sql
-- Full tree with document metadata
SELECT * FROM v_chunk_tree WHERE source_path = 'docs/report.pdf';

-- Per-document ingestion stats
SELECT * FROM v_ingestion_stats;
```

---

## Configuration Reference

All values are read from environment variables or `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `AZURE_OPENAI_ENDPOINT` | — | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_API_KEY` | — | Azure OpenAI API key |
| `AZURE_OPENAI_API_VERSION` | `2024-10-01-preview` | API version |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | `gpt-4.1-mini` | Chat/Enrich LLM deployment |
| `AZURE_OPENAI_EMBED_DEPLOYMENT` | `text-embedding-3-small` | Embedding deployment |
| `EMBED_DIMENSIONS` | `1536` | Embedding vector dimensions |
| `DATABASE_URL` | `postgresql://...` | PostgreSQL connection string |
| `L1_MAX_TOKENS` | `2048` | Max tokens per L1 chunk before sibling split |
| `CHUNK_OVERLAP_SENTENCES` | `1` | Sentences to prepend as overlap on L2/L3 |
| `ENRICH_CONCURRENCY` | `5` | Max parallel GPT calls during Enrich |
| `ENRICH_MAX_KEYWORDS` | `10` | Max keywords per enriched chunk |
| `ENRICH_MAX_ENTITIES` | `20` | Max entities per enriched chunk |
| `EMBED_BATCH_SIZE` | `100` | Chunks per embedding API call |
| `EMBED_MAX_RETRIES` | `3` | Retry attempts on embedding failure |
| `EMBED_RETRY_WAIT_SECONDS` | `2.0` | Base wait for exponential backoff |
| `HNSW_M` | `16` | HNSW index M parameter |
| `HNSW_EF_CONSTRUCTION` | `64` | HNSW ef_construction parameter |

---

## Running Tests

```bash
# Unit tests only (no DB, no API calls required)
pytest tests/unit -v
# or: make test

# With coverage
pytest tests/unit --cov=ingestion_agent --cov-report=term-missing

# All tests (requires local postgres with pgvector)
pytest tests -v
```

Unit test coverage:

| Test file | Covers |
|-----------|--------|
| `test_inject.py` | Loader routing, hash computation, error handling |
| `test_clean_normalize.py` | HTML stripping, dedup, unicode NFC, language detection |
| `test_chunk_strategies.py` | Hierarchy, parent-child IDs, overlap, token counts |

---

## Extending the Pipeline

### Adding a new file type

1. Create a loader in `adapters/loaders/yourtype.py`:
   ```python
   class YourLoader:
       def load(self, path: Path) -> tuple[str, dict]: ...
   ```

2. Register the extension in `adapters/loaders/registry.py`:
   ```python
   EXTENSION_TO_TYPE[".xyz"] = "yourtype"
   ```

3. Create a strategy in `chunking/yourtype_strategy.py` implementing `build_tree()`.

4. Register the strategy in `chunking/registry.py`:
   ```python
   _REGISTRY["yourtype"] = YourTypeChunkStrategy()
   ```

5. Add the loader to `_LOADERS` in `pipeline/stages/inject.py`.

6. Add the extension to `SUPPORTED_EXTENSIONS` in `main.py`.

### Changing the LLM or embedding model

Update `.env`:
```env
AZURE_OPENAI_DEPLOYMENT_NAME=your-new-chat-deployment
AZURE_OPENAI_EMBED_DEPLOYMENT=your-new-embed-deployment
EMBED_DIMENSIONS=3072   # if using text-embedding-3-large
```

If changing embedding dimensions, re-run migration after dropping the old `chunks` table (embedding column size is fixed at schema creation).

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `llama-index-core` | Document model, node parsers |
| `openai` | Azure OpenAI SDK (chat + embeddings) |
| `instructor` | Structured LLM output (Pydantic v2) |
| `pdfplumber` | PDF text + font metadata extraction |
| `python-docx` | DOCX paragraph style extraction |
| `trafilatura` | HTML boilerplate removal |
| `tree-sitter-languages` | AST-based code chunking |
| `spacy` | Sentence segmentation (en_core_web_sm) |
| `tiktoken` | Token counting (cl100k_base) |
| `langdetect` | Language detection |
| `psycopg[binary]` | Async PostgreSQL driver |
| `pgvector` | pgvector Python type registration |
| `pydantic-settings` | Environment-based configuration |
| `tenacity` | Retry with exponential backoff |
| `typer` + `rich` | CLI and formatted output |
| `loguru` | Structured logging |
