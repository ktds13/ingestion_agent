# Ingestion Agent

LlamaIndex-based hierarchical ingestion pipeline with Azure OpenAI and pgvector.

## Pipeline Stages

```
Inject → Clean → Normalize → Chunk → Enrich → Embed → Store
```

| Stage | File | Responsibility |
|-------|------|----------------|
| Inject | `pipeline/stages/inject.py` | Load file, compute SHA-256, route to typed loader |
| Clean | `pipeline/stages/clean.py` | Strip HTML, noise, boilerplate, duplicate paragraphs |
| Normalize | `pipeline/stages/normalize.py` | Unicode NFC, smart quotes, whitespace, language detect |
| Chunk | `pipeline/stages/chunk.py` | Type-aware hierarchical splitting (L1/L2/L3) |
| Enrich | `pipeline/stages/enrich.py` | GPT-4.1-mini: summary + keywords + entities (L1+L2 only) |
| Embed | `pipeline/stages/embed.py` | text-embedding-3-small, batched, retry |
| Store | `pipeline/stages/store.py` | pgvector upsert with parent-child FK, hash dedup |

## Setup

### 1. Install dependencies

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

### 2. Configure environment

Copy `.env.example` to `.env` and set your values:

```bash
cp .env.example .env
```

Required variables:
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_API_VERSION`
- `AZURE_OPENAI_DEPLOYMENT_NAME` — chat/enrich LLM (e.g. `gpt-4.1-mini`)
- `AZURE_OPENAI_EMBED_DEPLOYMENT` — embedding model (e.g. `text-embedding-3-small`)
- `DATABASE_URL` — PostgreSQL connection string

### 3. Run database migration

```bash
python -m ingestion_agent.main migrate
```

## Usage

```bash
# Ingest a single file
python -m ingestion_agent.main ingest path/to/document.pdf

# Ingest a directory recursively
python -m ingestion_agent.main ingest ./docs --recursive

# Dry-run (all stages except Embed and Store)
python -m ingestion_agent.main ingest doc.pdf --dry-run

# Force re-ingest even if file is unchanged
python -m ingestion_agent.main ingest doc.pdf --force

# Run pipeline only up to a specific stage (for debugging)
python -m ingestion_agent.main ingest doc.pdf --until-stage chunk

# Show DB statistics
python -m ingestion_agent.main status
```

## Supported File Types

| Extension | Input Type | Chunk Strategy |
|-----------|-----------|----------------|
| `.pdf` | pdf | Font-size heading detection → paragraph → sentence |
| `.docx` | docx | Heading 1/2 styles → paragraph → sentence |
| `.md`, `.markdown` | markdown | `#`/`##` headings → paragraph → sentence |
| `.html`, `.htm` | html | trafilatura extraction → heading → paragraph → sentence |
| `.txt`, `.rst`, `.csv` | text | Blank-line heuristic → paragraph → sentence |
| `.py`, `.ts`, `.js`, `.java`, `.go`, `.rs`, ... | code | tree-sitter AST → class/func → block |

## Chunking Hierarchy

```
L1 (Section)      ← section heading / class / file
  L2 (Paragraph)  ← paragraph / function
    L3 (Sentence) ← sentence / logical code block
```

**Overlap strategy:**
- L2 chunks prepend the last sentence of the previous L2 sibling
- L3 chunks prepend the last sentence of the previous L3 sibling
- Code L2: prepend module imports + class signature
- Code L3: prepend parent function signature

Overlap is stored as `overlap_prefix` (clean, no duplication in DB).  
`embed_content = overlap_prefix + content` — only the embedding uses it.

## Enrichment

- Runs GPT-4.1-mini (Azure) on **L1 and L2 chunks only**
- L2 prompt includes parent L1 summary for context-aware extraction
- L3 chunks inherit keywords and entities from their parent L2
- Structured output via `instructor` (Pydantic v2 validated)
- Concurrent: up to `ENRICH_CONCURRENCY` (default 5) parallel API calls

## Deduplication

Re-ingesting the same file:
- **Same hash** → skipped (no DB writes)
- **Changed hash** → existing chunks deleted (CASCADE), full re-ingest
- **`--force`** → always re-ingest regardless of hash

## Database Schema

See `migrations/001_initial.sql` for full schema.

Key tables:
- `documents` — one row per file, keyed by `source_path`
- `chunks` — hierarchical chunks with `parent_id` FK and `vector(1536)` embedding

Useful views:
- `v_chunk_tree` — chunks joined with document metadata
- `v_ingestion_stats` — per-document chunk counts and token totals

## Adding a New File Type

1. Create a loader in `adapters/loaders/yourtype.py` implementing `load(path) -> (str, dict)`
2. Register the extension in `adapters/loaders/registry.py` (`EXTENSION_TO_TYPE`)
3. Create a strategy in `chunking/yourtype_strategy.py` implementing `build_tree(doc) -> ChunkTree`
4. Register the strategy in `chunking/registry.py`
5. Add loader to `_LOADERS` dict in `pipeline/stages/inject.py`
6. Add extension to `SUPPORTED_EXTENSIONS` in `main.py`

## Running Tests

```bash
# Unit tests (no DB, no API calls)
pytest tests/unit -v

# All tests (requires local postgres with pgvector)
pytest tests -v

# With coverage
pytest tests/unit --cov=ingestion_agent --cov-report=term-missing
```

## Architecture Decisions

- **Pydantic v2 frozen models** as stage contracts — mutations raise errors
- **`instructor`** for LLM structured output — validated at parse time, no JSON wrangling
- **Overlap stored separately** from `content` — clean DB, full embedding context
- **L1→L2→L3 insert order** in Store — satisfies FK constraint without deferred constraints
- **SHA-256 on raw bytes** — language-agnostic, works for binary formats (PDF)
- **`asyncio.Semaphore`** in Enrich — rate-limits parallel LLM calls without thread overhead

---

## Query Layer

### Pipeline

```
UserQuery
  → [QueryProcessing]   ProcessedQuery
  → [Retriever]         RawHits
  → [PostProcessing]    RankedHits
  → [ContextSelection]  ContextBundle
```

### Package layout

```
ingestion_agent/query/
├── __init__.py          # re-exports QueryEngine, UserQuery, ContextBundle
├── engine.py            # QueryEngine: orchestrates all 4 stages
├── models.py            # frozen Pydantic contracts between stages
├── api.py               # FastAPI app (POST /query, GET /healthz, GET /readyz)
├── stages/
│   ├── process.py       # Stage 1: rewrite + HyDE + decomposition
│   ├── retrieve.py      # Stage 2: hybrid retrieval + RRF fusion + auto-merging
│   ├── postprocess.py   # Stage 3: similarity cutoff + dedup + LLM rerank
│   └── select.py        # Stage 4: token-budgeted packing + citations
└── adapters/
    ├── llm.py           # Cached Azure LLM + Embedding singletons
    ├── vector_store.py  # Raw-SQL pgvector + keyword search over chunks table
    └── docstore.py      # Parent/child chunk fetcher (auto-merge, breadcrumbs)
```

### Stage details

| Stage | File | Key operations |
|---|---|---|
| QueryProcessing | `stages/process.py` | LLM rewrite; keyword extraction; optional decomposition (≤3 sub-questions); optional HyDE (hypothetical doc + embedding); embed rewritten query |
| Retriever | `stages/retrieve.py` | Vector HNSW search per embedding (main + HyDE + subqueries concurrently); GIN keyword search; Reciprocal Rank Fusion; hierarchical auto-merging (L3→L2→L1 when threshold siblings share a parent) |
| PostProcessing | `stages/postprocess.py` | Similarity cutoff (drop below `query_score_cutoff`); dedup by parent path; LLM rerank via instructor-patched `AsyncAzureOpenAI` |
| ContextSelection | `stages/select.py` | tiktoken-based token budget; citation header per chunk; recursive-CTE breadcrumb fetch; returns `ContextBundle` |

### Python API usage

```python
from ingestion_agent.query import QueryEngine, UserQuery, RetrievalFilters

engine = QueryEngine()

# Async
bundle = await engine.aquery(
    UserQuery(
        text="How does hierarchical chunking improve RAG retrieval?",
        top_k=8,
        filters=RetrievalFilters(input_type="pdf"),
        max_context_tokens=4096,
    )
)

print(bundle.packed_text)   # ready-to-use context string
print(bundle.citations)     # [{index, chunk_id, source_path, level, parent_breadcrumb, score}]

# Sync wrapper
bundle = engine.query(UserQuery(text="What is pgvector?"))
```

### FastAPI service

```bash
pip install -e ".[api]"
uvicorn ingestion_agent.query.api:app --reload --port 8080
```

```
POST /query
GET  /healthz   # liveness
GET  /readyz    # DB connectivity check
```

Example request:

```json
{
  "text": "Explain the chunking hierarchy",
  "top_k": 10,
  "filters": {"input_type": "markdown"},
  "max_context_tokens": 6000
}
```

### New configuration variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `QUERY_ENABLE_HYDE` | `true` | Generate hypothetical answer doc before embedding |
| `QUERY_ENABLE_DECOMPOSITION` | `true` | Decompose complex queries into ≤3 sub-questions |
| `QUERY_REWRITE_MODEL` | `""` (use main LLM) | Override Azure deployment for rewrite/rerank |
| `QUERY_TOP_K` | `20` | Candidates fetched per vector search pass |
| `QUERY_MERGE_THRESHOLD` | `3` | Siblings needed to promote to parent in auto-merge |
| `QUERY_KEYWORD_WEIGHT` | `0.3` | RRF weight for keyword-search list vs vector lists |
| `QUERY_USE_HYBRID` | `true` | Enable keyword/full-text alongside vector search |
| `QUERY_HNSW_EF_SEARCH` | `40` | HNSW recall/speed parameter at query time |
| `QUERY_SCORE_CUTOFF` | `0.20` | Drop hits with fused score below this value |
| `QUERY_RERANK_TOP_N` | `10` | Hits retained after LLM reranking |
| `QUERY_RERANK_CONCURRENCY` | `5` | Parallel LLM calls during rerank |
| `QUERY_MAX_CONTEXT_TOKENS` | `6000` | Default token budget for packed context |
| `QUERY_CITATION_FORMAT` | `bracket` | Citation style: `bracket` or `markdown` |

### Migration 002

`migrations/002_query_layer.sql` adds generated `tsvector` columns (`content_tsv`, `summary_tsv`) with GIN indexes for true BM25-style full-text scoring. The retriever auto-detects whether this migration has been applied; if not, it falls back to keyword-array GIN overlap. Apply with:

```bash
python -m ingestion_agent.main migrate
```

### Query layer architecture decisions

- **Frozen Pydantic models** between every stage — same contract discipline as the ingestion pipeline
- **`instructor` + structured output** for rewrite/decompose/rerank — no JSON parsing, validated at parse time
- **RRF (Reciprocal Rank Fusion)** for score merging — parameter-free, robust across vector + keyword + per-subquery lists
- **Auto-merging replicates LlamaIndex `AutoMergingRetriever`** against our Postgres schema — no secondary in-memory store needed
- **`lru_cache` singletons** for LLM + Embedding clients — one init per process, reused across all requests
- **`asyncio.gather`** for concurrent LLM calls (rewrite + HyDE) and concurrent vector searches (main + HyDE + subqueries)
- **Feature-detected tsvector** — migration 002 is optional; keyword-array fallback ensures zero downtime upgrades
