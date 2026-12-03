"""
PageIndex Vectorless RAG for NPCI UPI and RuPay Circulars.

Instead of chunking and vector embeddings, this package builds a hierarchical
PageIndex tree for each circular and answers a question by LLM reasoning alone:
1. Navigation through the agents.md guides of the library (product, topic,
   then the circulars listed in the topic guide)
2. Tree search over each chosen circular's PageIndex tree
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
