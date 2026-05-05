"""
Central configuration via pydantic-settings.
All values are read from environment variables or .env file.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Azure OpenAI ──────────────────────────────────────────────────────────
    azure_openai_endpoint: str = Field(..., description="Azure OpenAI endpoint URL")
    azure_openai_api_key: str = Field(..., description="Azure OpenAI API key")
    azure_openai_api_version: str = Field(
        default="2024-10-01-preview", description="Azure OpenAI API version"
    )
    azure_openai_deployment_name: str = Field(
        default="gpt-4.1-mini", description="Deployment name for chat/enrich LLM"
    )
    azure_openai_embed_deployment: str = Field(
        default="text-embedding-ada-002",
        description="Deployment name for embeddings model",
    )
    embed_dimensions: int = Field(default=1536, description="Embedding vector dimensions")

    # ── PostgreSQL / pgvector ─────────────────────────────────────────────────
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/ingestion",
        description="PostgreSQL connection string (psycopg3 format)",
    )

    # ── Pipeline tuning ───────────────────────────────────────────────────────
    # PDF image extraction & captioning
    pdf_extract_images: bool = Field(
        default=False,
        description="Extract and caption embedded images from PDFs (requires pymupdf)",
    )
    pdf_image_vision_deployment: str = Field(
        default="gpt-4o",
        description="Azure OpenAI deployment name for vision-based image captioning",
    )
    pdf_image_caption_max_tokens: int = Field(
        default=512,
        description="Max tokens per image caption from the vision LLM",
    )

    # Chunking
    l1_max_tokens: int = Field(
        default=2048,
        description="Maximum tokens for an L1 (section) chunk before splitting into siblings",
    )
    chunk_overlap_sentences: int = Field(
        default=1,
        description="Number of trailing sentences to prepend as overlap on L2/L3 chunks",
    )

    # Enrichment
    enrich_concurrency: int = Field(
        default=5,
        description="Max concurrent GPT-4 calls during the Enrich stage",
    )
    enrich_max_keywords: int = Field(default=10)
    enrich_max_entities: int = Field(default=20)

    # Embedding
    embed_batch_size: int = Field(
        default=100,
        description="Number of chunks per OpenAI embedding API call",
    )
    embed_max_retries: int = Field(default=3)
    embed_retry_wait_seconds: float = Field(default=2.0)

    # Store
    hnsw_m: int = Field(default=16, description="HNSW index M parameter")
    hnsw_ef_construction: int = Field(default=64, description="HNSW ef_construction")

    # ── Chat / RAG ────────────────────────────────────────────────────────────
    chat_top_k: int = Field(
        default=8,
        description="Number of chunks retrieved per query",
    )
    chat_context_tokens: int = Field(
        default=3000,
        description="Max tokens allocated for packed retrieved context",
    )
    chat_history_max_tokens: int = Field(
        default=2000,
        description="Max tokens of conversation history sent per request",
    )
    chat_system_prompt: str = Field(
        default=(
            "You are a helpful assistant. "
            "Answer questions using ONLY the provided context. "
            "Cite sources with [N] numbers matching the context. "
            "If the context is insufficient, say so clearly."
        ),
        description="System prompt prepended before context on every chat request",
    )

    # ── Query / Chat v2 ──────────────────────────────────────────────────────
    query_enable_hyde: bool = Field(
        default=True,
        description="Generate a hypothetical answer document before embedding (HyDE)",
    )
    query_enable_decomposition: bool = Field(
        default=True,
        description="Decompose complex queries into up to 3 sub-questions",
    )
    query_rewrite_model: str = Field(
        default="",
        description="Azure deployment override for rewrite/rerank LLM (empty = use main LLM)",
    )
    query_top_k: int = Field(default=20, description="Candidates fetched per vector search pass")
    query_merge_threshold: int = Field(
        default=3,
        description="Min sibling count at L3 needed to promote to parent L2 in auto-merge",
    )
    query_keyword_weight: float = Field(
        default=0.3,
        description="RRF weight assigned to keyword/full-text search list vs vector lists",
    )
    query_use_hybrid: bool = Field(
        default=True,
        description="Enable BM25 keyword search alongside vector search",
    )
    query_hnsw_ef_search: int = Field(
        default=40,
        description="HNSW ef_search parameter (recall vs latency trade-off)",
    )
    query_score_cutoff: float = Field(
        default=0.01,
        description=(
            "Drop hits whose normalised RRF score (0–1) falls below this value. "
            "RRF scores are normalised so the top hit always equals 1.0; "
            "0.01 acts as a safety net to discard near-zero stragglers."
        ),
    )
    query_rerank_top_n: int = Field(
        default=10,
        description="Number of hits kept after LLM reranking",
    )
    query_rerank_concurrency: int = Field(
        default=5,
        description="Parallel LLM calls during reranking stage",
    )
    query_max_context_tokens: int = Field(
        default=6000,
        description="Default token budget for packed context passed to the LLM",
    )
    query_citation_format: str = Field(
        default="bracket",
        description="Citation style: 'bracket' [N] or 'markdown' [[N]](source)",
    )

    # ── Server / UI ───────────────────────────────────────────────────────────
    upload_dir: Path = Field(
        default=Path("./uploads"),
        description="Directory where uploaded files are temporarily saved",
    )
    upload_max_bytes: int = Field(
        default=50 * 1024 * 1024,
        description="Maximum file upload size in bytes (default 50 MB)",
    )
    allowed_origins: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:8080"],
        description="CORS allowed origins",
    )

    @field_validator("azure_openai_endpoint")
    @classmethod
    def strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")


# Singleton — import this everywhere
settings = Settings()
