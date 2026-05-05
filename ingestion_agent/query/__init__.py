"""
ingestion_agent.query — LlamaIndex Workflow-based RAG query engine.

Public API:
    from ingestion_agent.query import QueryEngine, UserQuery, RetrievalFilters, ContextBundle
"""

from ingestion_agent.query.engine import QueryEngine
from ingestion_agent.query.models import (
    ContextBundle,
    ProcessedQuery,
    RankedHits,
    RawHits,
    RetrievalFilters,
    UserQuery,
)

__all__ = [
    "QueryEngine",
    "UserQuery",
    "RetrievalFilters",
    "ContextBundle",
    "ProcessedQuery",
    "RawHits",
    "RankedHits",
]
