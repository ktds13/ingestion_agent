-- Migration 002: Query layer enhancements
-- Adds full-text search support (tsvector) on top of the ingestion schema.
-- Run via: python -m ingestion_agent.main migrate
--
-- Safe to apply on an existing database — uses IF NOT EXISTS guards.
-- The generated column is populated automatically by Postgres on INSERT/UPDATE.

-- ── Full-text search column ────────────────────────────────────────────────────
-- content_tsv is a GENERATED column that Postgres maintains automatically.
-- It indexes the chunk content for BM25-style ts_rank scoring.
-- The query layer detects this column at startup (information_schema check);
-- if absent it falls back to keyword-array GIN overlap search.

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS content_tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED;

-- GIN index for fast tsvector lookups
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv
    ON chunks
    USING GIN (content_tsv);

-- ── Summary full-text index (optional, for summary-based retrieval) ────────────
ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS summary_tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('english', coalesce(summary, ''))) STORED;

CREATE INDEX IF NOT EXISTS idx_chunks_summary_tsv
    ON chunks
    USING GIN (summary_tsv);
