"""
PageIndex Vectorless RAG for NPCI UPI and RuPay Circulars.

Instead of chunking and vector embeddings, this package builds a hierarchical
PageIndex tree for each circular and performs two-stage LLM reasoning:
1. Document-level reasoning over the Circulars Catalog
2. Tree-search reasoning over each selected circular's PageIndex tree
"""

from .config import PipelineConfig, LLMConfig, PageIndexConfig, RetrievalConfig
from .models import (
    PageContent,
    PageNode,
    CircularMetadata,
    DocumentTree,
    CatalogEntry,
    RetrievedNode,
    RetrievalResult,
    QueryResult,
)

__all__ = [
    "PipelineConfig",
    "LLMConfig",
    "PageIndexConfig",
    "RetrievalConfig",
    "PageContent",
    "PageNode",
    "CircularMetadata",
    "DocumentTree",
    "CatalogEntry",
    "RetrievedNode",
    "RetrievalResult",
    "QueryResult",
]
