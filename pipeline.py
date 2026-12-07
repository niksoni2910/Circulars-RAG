"""
End-to-End Vectorless PageIndex RAG Pipeline for NPCI Circulars.

Architecture (Vectorless — no embeddings, no chunking, no vector DB):
    1. Indexing:  PDF -> PyMuPDF Page Extraction -> PageIndex Hierarchical Tree + Summaries -> JSON + Catalog
    2. Retrieval: Query -> LLM reads the agents.md library (product, topic, circulars) -> LLM searches each PageIndex tree -> Pages
    3. Answer:    Query + Exact Retrieved Pages -> Grounded Answer with Circular & Page Citations
"""

import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any

from pageindex_rag.config import PipelineConfig
from pageindex_rag.common.llm_client import LLMClient
from pageindex_rag.models import DocumentTree, RetrievalResult, QueryResult
from pageindex_rag.ingestion.tree_indexer import PageIndexTreeBuilder
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.retrieval import VectorlessRetriever
from pageindex_rag.answering import (
    ANSWER_FALLBACK_PREFIX,
    GroundedAnswerer,
    is_abstention_or_insufficient,
)
from pageindex_rag.ingestion.pdf_extractor import make_doc_id
from pageindex_rag.library import infer_product, normalize_product

logger = logging.getLogger(__name__)


class CircularsRAGPipeline:
    """End-to-end PageIndex vectorless RAG pipeline for circulars."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        env_path: Optional[Path] = None,
    ):
        self.config = config or PipelineConfig.from_env(env_path=env_path)
        self.llm = LLMClient(self.config.llm)
        self.catalog = PageIndexCatalog(self.config.output_dir)
        self.indexer = PageIndexTreeBuilder(self.config, self.llm)
        self.retriever = VectorlessRetriever(self.config, self.llm, self.catalog)
        self.answerer = GroundedAnswerer(self.config, self.llm)

    def index_pdf(
        self,
        pdf_path: str | Path,
        force: bool = False,
        use_llm: Optional[bool] = None,
        product: Optional[str] = None,
    ) -> DocumentTree:
        """
        Index a single circular PDF into a PageIndex hierarchical tree.

        Args:
            pdf_path: Path to the circular PDF.
            force: Re-index even if the tree JSON already exists.
            use_llm: Override LLM tree building (defaults to True if LLM is configured).
            product: Optional NPCI product override; otherwise inferred from the path.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        expected_product = normalize_product(product) if product else infer_product(str(path))
        doc_id = make_doc_id(path)
        if not force and self.catalog.has_document(doc_id):
            tree = self.catalog.load_document_tree(doc_id)
            if tree.metadata.product != expected_product:
                tree.metadata.product = expected_product
                self.catalog.save_document_tree(tree)
            else:
                logger.info("Already indexed (skipping): %s", path.name)
            return tree

        tree = self.indexer.build_from_pdf(path, use_llm=use_llm, product=expected_product)
        routed = self.place_topics(tree) if use_llm is not False else None
        subtopics = self.place_subtopics(tree, routed) if routed else None
        self.catalog.save_document_tree(tree, routed_topics=routed, routed_subtopics=subtopics)
        return tree

    def place_topics(self, tree: DocumentTree) -> Optional[list]:
        """Topics for a newly built circular, chosen by reading the library's
        agents.md guides (library.py). None when the LLM is not configured or no
        valid topic was chosen; the keyword lists in topics.py decide then."""
        if not self.config.llm.is_configured:
            return None
        meta = tree.metadata
        topics = self.retriever.navigator.place(
            normalize_product(meta.product or infer_product(meta.filename)),
            meta.circular_number,
            meta.subject,
            meta.doc_description,
        )
        if topics:
            logger.info("Placed %s in: %s", meta.filename, "; ".join(topics))
        return topics or None

    def place_subtopics(self, tree: DocumentTree, topics: Optional[list]) -> Optional[list]:
        """Subtopics in those of a circular's topics that are split into subtopics,
        chosen by reading each topic's agents.md guide. None when none was chosen; the
        keyword lists in topics.py decide then."""
        if not self.config.llm.is_configured or not topics:
            return None
        meta = tree.metadata
        subtopics = self.retriever.navigator.place_subtopics(
            normalize_product(meta.product or infer_product(meta.filename)),
            topics,
            meta.circular_number,
            meta.subject,
            meta.doc_description,
        )
        return subtopics or None

    def retrieve(self, query: str) -> RetrievalResult:
        """Read the agents.md library, then the chosen circulars' trees, to find pages."""
        if not self.config.llm.is_configured:
            raise RuntimeError(
                "LLM is not configured. Copy .env.example to .env and set LLM_API_KEY / LLM_BASE_URL."
            )
        return self.retriever.retrieve(query)

    def query(self, question: str) -> QueryResult:
        """Retrieve relevant circular pages via PageIndex reasoning and synthesize a cited answer."""
        start = time.time()
        retrieval = self.retrieve(question)
        answer_text, citations = self.answerer.answer(question, retrieval)
        if (
            self.config.retrieval.enable_targeted_retry
            and not answer_text.startswith(ANSWER_FALLBACK_PREFIX)
            and (not retrieval.pages_context or is_abstention_or_insufficient(answer_text))
        ):
            retried = self.retriever.retry_retrieve(question, retrieval)
            if retried and retried.pages_context:
                retrieval = retried
                answer_text, citations = self.answerer.answer(question, retrieval)
        elapsed = round(time.time() - start, 2)

        return QueryResult(
            query=question,
            answer=answer_text,
            citations=citations,
            retrieval=retrieval,
            model_used=self.config.llm.effective_query_model,
            elapsed_seconds=elapsed,
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics of the indexed circulars catalog."""
        entries = self.catalog.load_catalog()
        return {
            "total_indexed": len(entries),
            "llm_indexed": sum(1 for e in entries if e.indexing_mode == "llm"),
            "heuristic_indexed": sum(1 for e in entries if e.indexing_mode == "heuristic"),
            "total_pages": sum(e.page_count for e in entries),
            "ocr_pages": sum(e.ocr_page_count for e in entries),
            "tables_extracted": sum(e.table_count for e in entries),
            "flagged_circulars": sum(1 for e in entries if e.flagged_pages),
            "catalog_path": str(self.catalog.catalog_path),
        }


def create_pipeline(
    env_path: Optional[str | Path] = None,
    input_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> CircularsRAGPipeline:
    """Factory helper matching general_rag_pipeline's create_pipeline() convention."""
    cfg = PipelineConfig.from_env(env_path=Path(env_path) if env_path else None)
    if input_dir:
        cfg.input_dir = Path(input_dir)
    if output_dir:
        cfg.output_dir = Path(output_dir)
    return CircularsRAGPipeline(config=cfg)
