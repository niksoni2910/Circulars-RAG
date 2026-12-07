"""The retriever: from a question to the pages that answer it."""

import re
from typing import Any, Dict, List, Optional

from ..common import financial_year as fy
from ..catalog.store import PageIndexCatalog
from ..catalog.labels import citation_label, entry_circular_keys, guide_label
from ..common.circular_ids import circular_keys
from ..config import LARGE_CONTEXT_TOKENS, PipelineConfig
from ..library.navigator import LibraryNavigator
from ..library.guide_writer import one_line_summary
from ..library.guide_format import read_circulars
from ..common.llm_client import LLMClient
from ..models import CatalogEntry, RetrievalResult
from ..catalog.term_index import TermIndex, load_term_index, tree_fingerprint
from .selection import (
    LARGE_MAX_LINKED_EXTRA,
    LARGE_MAX_LINKED_PER_DOC,
    MAX_COMPARISON_YEARS,
    MAX_LINKED_EXTRA,
    MAX_LINKED_PER_DOC,
    MAX_RULE_LINKED_EXTRA,
    add_linked,
    add_series_years,
    drop_copies,
    is_comparison,
    oldest_first_within_chains,
    pick_series_year,
)
from .question_parts import MAX_DOCS_PER_PART
from .question_parts import QuestionPartsMixin
from .tree_search import TreeSearchMixin
from .page_context import PageContextMixin


class VectorlessRetriever(QuestionPartsMixin, TreeSearchMixin, PageContextMixin):
    """Reads the library guides to choose circulars, then each circular's tree to
    choose sections (see the module docstring)."""

    def __init__(self, config: PipelineConfig, llm_client: LLMClient, catalog: PageIndexCatalog):
        self.config = config
        self.catalog = catalog
        self.navigator = LibraryNavigator(config, llm_client, catalog.library_dir)
        self.llm = llm_client
        self._term_index: Optional[TermIndex] = None

    def term_index(self, entries: List[CatalogEntry]) -> TermIndex:
        """The term index, kept in memory while no tree file changes."""
        fingerprint = tree_fingerprint(self.catalog.trees_dir, (e.doc_id for e in entries))
        if self._term_index is None or self._term_index.fingerprint != fingerprint:
            self._term_index = load_term_index(self.catalog.output_dir, self.catalog.trees_dir, entries)
        return self._term_index

    @property
    def llm(self) -> LLMClient:
        return self._llm

    @llm.setter
    def llm(self, client: LLMClient) -> None:
        # The navigator reads the guides with the same client.
        self._llm = client
        self.navigator.llm = client

    def retrieve(self, query: str) -> RetrievalResult:
        parts = self._split_question(query)
        if len(parts) < 2:
            return self._retrieve_one(query, self.config.retrieval.max_docs_to_retrieve)
        max_docs = min(self.config.retrieval.max_docs_to_retrieve, MAX_DOCS_PER_PART)
        return self._merge_parts(query, parts, [self._retrieve_one(part, max_docs) for part in parts])

    def _retrieve_one(self, query: str, max_docs: int) -> RetrievalResult:
        entries = self.catalog.load_catalog()
        if not entries:
            raise ValueError(
                f"No indexed circulars found in {self.catalog.catalog_path}. "
                "Run batch_index.py or pipeline.index_pdf() first."
            )
        entries_by_id = {entry.doc_id: entry for entry in entries}

        # A circular named by number is read directly; navigation fills the rest.
        named_keys = circular_keys(query)
        named = [e.doc_id for e in entries if named_keys and named_keys & entry_circular_keys(e)][:max_docs]
        route = self.navigator.route(query)
        index_terms = self.navigator.index_terms(query)
        index_hits: Dict[str, Any] = {}

        def index_listing(already: List[str], budget_chars: int) -> str:
            products = set(route.products)
            allowed = {e.doc_id for e in entries if not products or e.product in products} - set(already)
            hits = self.term_index(entries).lookup(index_terms, allowed)
            lines: List[str] = []
            used = 0
            for number, hit in enumerate(hits, start=1):
                entry = entries_by_id[hit.doc_id]
                found = "; ".join(f'"{title}"' for title in hit.sections[:3])
                line = (f"{number}. {guide_label(entry) or entry.filename} | {entry.date or 'no date'} | "
                        f"{one_line_summary(entry)[:240]} Index: {', '.join(hit.terms)} -> {found} "
                        f"(`{entry.doc_id}`)")
                if used + len(line) + 1 > budget_chars:
                    break
                lines.append(line)
                used += len(line) + 1
                index_hits[hit.doc_id] = hit
            return "\n".join(lines)

        chosen, circular_steps = self.navigator.choose_circulars(query, route, max_docs, index_listing)
        doc_ids = drop_copies(list(dict.fromkeys(named + chosen)), entries_by_id)[:max_docs]
        doc_ids, series_from = pick_series_year(doc_ids, entries_by_id, fy.named_in(query))
        doc_ids, rule_linked_from = self.catalog.rule_registry.expand_verified(
            doc_ids, limit=MAX_RULE_LINKED_EXTRA
        )
        doc_ids = [doc_id for doc_id in doc_ids if doc_id in entries_by_id]
        rule_linked_from = {doc_id: origin for doc_id, origin in rule_linked_from.items()
                            if doc_id in entries_by_id}
        large = self.config.llm.context_tokens >= LARGE_CONTEXT_TOKENS
        compare = large and is_comparison(query)
        comparison_from: Dict[str, str] = {}
        if compare:
            doc_ids, comparison_from = add_series_years(doc_ids, entries_by_id, MAX_COMPARISON_YEARS)
        doc_ids, linked_from = add_linked(
            doc_ids,
            entries_by_id,
            LARGE_MAX_LINKED_PER_DOC if large else MAX_LINKED_PER_DOC,
            max_docs + (LARGE_MAX_LINKED_EXTRA if large else MAX_LINKED_EXTRA)
            + MAX_RULE_LINKED_EXTRA + len(comparison_from),
        )
        from_index = {d for d in chosen if d in index_hits}

        def name(doc_id: str) -> str:
            entry = entries_by_id[doc_id]
            return citation_label(entry) or entry.filename

        def reason(doc_id: str) -> str:
            if doc_id in rule_linked_from:
                return f"verified rule relationship to {name(rule_linked_from[doc_id])}"
            if doc_id in linked_from:
                return f"linked by number to {name(linked_from[doc_id])}"
            if doc_id in comparison_from:
                return f"another year of {name(comparison_from[doc_id])}, for comparison"
            if doc_id in series_from:
                return f"year named in the question, in place of {name(series_from[doc_id])}"
            if doc_id in named:
                return "named in the question"
            if doc_id in from_index:
                return f"term index: {', '.join(index_hits[doc_id].terms)}"
            return "chosen from its topic guide"

        selected_docs = [
            {
                "doc_id": doc_id,
                "circular_number": entries_by_id[doc_id].circular_number if doc_id in entries_by_id else "",
                "reason": reason(doc_id),
            }
            for doc_id in doc_ids
        ]
        # The circulars the chosen topic (or subtopic) guides list.
        in_topics = {
            doc_id for product, _, folder in route.topics
            for doc_id in read_circulars(self.navigator.topic_guide(product, folder)).values()
        }

        selections, stage2_trace = self._search_selected(query, selected_docs, entries_by_id)
        whole_document_ids = {
            doc_id for doc_id, trace in stage2_trace.items()
            if trace["selected_node_ids"] == ["all-pages"]
        }
        trace: Dict[str, Any] = {
            "navigation": {
                "products": route.products,
                "topics": [f"{product}/{topic}" for product, topic, _ in route.topics],
                "named_doc_ids": named,
                "index_terms": index_terms,
                "index_doc_ids": sorted(index_hits),
                "series_doc_ids": sorted(series_from),
                "linked_doc_ids": sorted(linked_from),
                "verified_rule_doc_ids": sorted(rule_linked_from),
                "candidate_doc_ids": sorted(in_topics | set(named) | set(index_hits)),
                "steps": route.steps + circular_steps,
            },
            "query_intent": {
                "kind": "current_rule"
                if re.search(r"\b(latest|currently|current|in force|applicable now|as of today|as of now)\b",
                             query, re.IGNORECASE)
                else "topic",
                "compare": compare,
            },
            "rule_registry": self.catalog.rule_context(doc_ids),
            "stage2_tree_search": stage2_trace,
        }

        retrieved_nodes, doc_pages = self._collect_doc_pages(selections, entries_by_id)
        pages_context = self._pack_pages_context(query, doc_pages, whole_document_ids)
        if large:
            pages_context = oldest_first_within_chains(pages_context, entries_by_id)
        return RetrievalResult(
            query=query,
            selected_docs=selected_docs,
            retrieved_nodes=retrieved_nodes,
            pages_context=pages_context,
            reasoning_trace=trace,
        )

    def retry_retrieve(self, query: str, initial: RetrievalResult, max_extra_docs: int = 2) -> Optional[RetrievalResult]:
        """Run one targeted recovery pass across the full term index when initial context was insufficient."""
        entries = self.catalog.load_catalog()
        if not entries:
            return None
        entries_by_id = {entry.doc_id: entry for entry in entries}
        already = {d.get("doc_id", "") for d in initial.selected_docs if d.get("doc_id")}
        nav = initial.reasoning_trace.get("navigation", {}) if isinstance(initial.reasoning_trace, dict) else {}
        terms = list(nav.get("index_terms") or [])
        if not terms:
            terms = self.navigator.index_terms(query)
        if not terms:
            return None

        allowed = set(entries_by_id) - already
        hits = self.term_index(entries).lookup(terms, allowed=allowed, limit=max_extra_docs)
        if not hits:
            return None

        extra_docs = [
            {
                "doc_id": hit.doc_id,
                "circular_number": entries_by_id[hit.doc_id].circular_number,
                "reason": f"targeted retry term index: {', '.join(hit.terms)}",
            }
            for hit in hits
        ]
        extra_selections, extra_stage2 = self._search_selected(query, extra_docs, entries_by_id)
        extra_nodes, extra_doc_pages = self._collect_doc_pages(extra_selections, entries_by_id)
        if not any(extra_doc_pages):
            return None

        # Keep newly found pages first so they are not crowded out by the earlier missed pass,
        # while retaining existing context pages behind them.
        existing_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for item in initial.pages_context:
            existing_by_doc.setdefault(item["doc_id"], []).append(item)
        combined_doc_pages = [p for p in extra_doc_pages if p] + list(existing_by_doc.values())
        pages_context = self._pack_pages_context(query, combined_doc_pages)

        new_ids = [d["doc_id"] for d in extra_docs]
        all_doc_ids = new_ids + [d.get("doc_id", "") for d in initial.selected_docs if d.get("doc_id")]
        trace = {
            **initial.reasoning_trace,
            "rule_registry": self.catalog.rule_context(all_doc_ids),
            "stage2_tree_search": {
                **initial.reasoning_trace.get("stage2_tree_search", {}),
                **extra_stage2,
            },
            "targeted_retry": {
                "terms": terms,
                "added_doc_ids": new_ids,
            },
        }
        return RetrievalResult(
            query=query,
            selected_docs=extra_docs + list(initial.selected_docs),
            retrieved_nodes=extra_nodes + list(initial.retrieved_nodes),
            pages_context=pages_context,
            reasoning_trace=trace,
        )
