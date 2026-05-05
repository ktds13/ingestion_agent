-- Migration 001: Initial schema for ingestion agent
-- Run via: python -m ingestion_agent.main migrate

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;

-- ── Documents table ───────────────────────────────────────────────────────────
-- Deduplication anchor. One row per source file.
CREATE TABLE IF NOT EXISTS documents (
    id           UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    source_path  TEXT        NOT NULL UNIQUE,
    content_hash CHAR(64)    NOT NULL,        -- SHA-256 of raw file bytes
    input_type   TEXT        NOT NULL,        -- pdf | docx | markdown | html | text | code
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata     JSONB       NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);

-- ── Chunks table ──────────────────────────────────────────────────────────────
-- Hierarchical chunks. Parent-child via parent_id FK.
-- Level: 1=Section (L1), 2=Paragraph (L2), 3=Sentence (L3)
CREATE TABLE IF NOT EXISTS chunks (
    id             TEXT        PRIMARY KEY,          -- {doc_hash}:{level}:{seq}
    document_id    UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id      TEXT        REFERENCES chunks(id), -- NULL for L1 roots
    level          SMALLINT    NOT NULL CHECK (level IN (1, 2, 3)),
    content        TEXT        NOT NULL,              -- clean content, no overlap
    overlap_prefix TEXT,                              -- previous sibling trailing sentences
    summary        TEXT,                              -- LLM-generated (L1 + L2 only)
    keywords       TEXT[]      NOT NULL DEFAULT '{}',
    entities       JSONB       NOT NULL DEFAULT '[]',
    topics         TEXT[]      NOT NULL DEFAULT '{}',
    embedding      VECTOR(1536),                      -- text-embedding-3-small
    token_count    INT         NOT NULL DEFAULT 0,
    position       INT         NOT NULL DEFAULT 0,    -- ordering within parent
    metadata       JSONB       NOT NULL DEFAULT '{}'
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_id   ON chunks(parent_id);
CREATE INDEX IF NOT EXISTS idx_chunks_level        ON chunks(level);
CREATE INDEX IF NOT EXISTS idx_chunks_keywords     ON chunks USING GIN(keywords);
CREATE INDEX IF NOT EXISTS idx_chunks_topics       ON chunks USING GIN(topics);

-- HNSW vector index for approximate nearest-neighbour search
-- m=16, ef_construction=64 is a balanced default for most use cases
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ── Helpful views ─────────────────────────────────────────────────────────────

-- Full chunk tree view with document metadata joined
CREATE OR REPLACE VIEW v_chunk_tree AS
SELECT
    c.id,
    c.document_id,
    d.source_path,
    d.input_type,
    c.parent_id,
    c.level,
    c.content,
    c.overlap_prefix,
    c.summary,
    c.keywords,
    c.entities,
    c.topics,
    c.token_count,
    c.position,
    d.ingested_at
FROM chunks c
JOIN documents d ON d.id = c.document_id
ORDER BY d.source_path, c.level, c.position;

-- Stats view
CREATE OR REPLACE VIEW v_ingestion_stats AS
SELECT
    d.source_path,
    d.input_type,
    d.content_hash,
    d.ingested_at,
    COUNT(c.id)                                    AS total_chunks,
    SUM(CASE WHEN c.level = 1 THEN 1 ELSE 0 END)  AS l1_sections,
    SUM(CASE WHEN c.level = 2 THEN 1 ELSE 0 END)  AS l2_paragraphs,
    SUM(CASE WHEN c.level = 3 THEN 1 ELSE 0 END)  AS l3_sentences,
    SUM(c.token_count)                             AS total_tokens
FROM documents d
LEFT JOIN chunks c ON c.document_id = d.id
GROUP BY d.id, d.source_path, d.input_type, d.content_hash, d.ingested_at
ORDER BY d.ingested_at DESC;
