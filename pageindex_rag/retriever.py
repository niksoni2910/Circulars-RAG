"""Vectorless retrieval by reading: the agents.md library, then PageIndex trees.

    Question
      -> library/agents.md            product (skipped when the question names it)
      -> library/<product>/agents.md  one or two topics
      -> library/<product>/<topic>/agents.md   one or two subtopics, for a split topic
      -> the topic (or subtopic) guides         up to MAX_DOCS_TO_RETRIEVE circulars,
         and the term index (term_index.py)     for circulars the guides did not show
      -> each circular's PageIndex tree        sections and page ranges
      -> the pages, for the grounded answer (answerer.py)

Every choice is made by the LLM reading markdown or a tree outline; nothing is
scored by keyword or vector. A circular named by number in the question ("OC 39")
is looked up directly, like a call number in a card catalog. The term index is
looked up with terms the LLM names, like the index at the back of a book. A yearly
document (the RuPay insurance FAQs, for example) is read in the year the question
names (catalog.link_series). Two copies of one circular are read once. A chosen circular brings the
circulars linked to it by number (its addenda, or the circular it amends; see
catalog.link_addenda), so a rule and its later change are read together.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from . import financial_year as fy
from .answerer import ANSWER_SYSTEM_PROMPT, format_page_block
from .catalog import PageIndexCatalog, citation_label, entry_circular_keys, guide_label, has_own_number
from .circular_ids import circular_keys
from .config import LARGE_CONTEXT_TOKENS, PipelineConfig
from .library import LibraryNavigator, one_line_summary, read_circulars
from .llm_client import LLMClient
from .models import CatalogEntry, DocumentTree, RetrievedNode, RetrievalResult
from .term_index import TermIndex, load_term_index, tree_fingerprint

logger = logging.getLogger(__name__)


# Prompts are sized so prompt + reply fit the model's context window
# (config.llm.context_tokens). Measured on circular pages with gemma4:e4b, one
# token is 3.0-4.6 characters; the low end keeps the estimate on the safe side.
CHARS_PER_TOKEN = 3.0
STAGE2_REPLY_TOKENS = 400
ANSWER_REPLY_TOKENS = 600
# Chat template and prompt framing not counted in the texts passed to char_budget.
PROMPT_OVERHEAD_TOKENS = 48
# A chosen circular brings at most this many linked circulars (newest first), and
# links add at most this many circulars beyond MAX_DOCS_TO_RETRIEVE in all.
MAX_LINKED_PER_DOC = 2
MAX_LINKED_EXTRA = 2
MAX_RULE_LINKED_EXTRA = 4
# With a large context, a whole amendment chain is read and long answers
# (tables, timelines) have room.
LARGE_ANSWER_REPLY_TOKENS = 2000
LARGE_MAX_LINKED_PER_DOC = 6
LARGE_MAX_LINKED_EXTRA = 6
# Other years of a yearly document added to a comparison question.
MAX_COMPARISON_YEARS = 3

_COMPARISON_RE = re.compile(
    r"\b(?:compar\w*|differences?|differ(?:s|ed)?|chang(?:e|ed|es) (?:since|from|over|between)|"
    r"(?:how|what) (?:has|have|did) .{0,80}?chang\w*|over (?:time|the years)|year[- ]on[- ]year|"
    r"history of|timeline of|evol\w+|versus|vs\.?)(?!\w)",
    re.IGNORECASE,
)


def is_comparison(query: str) -> bool:
    """True for a question about how something differs or changed across circulars."""
    return bool(_COMPARISON_RE.search(query or ""))


# A compound question is routed one part at a time, so that one part does not take
# every topic and circular choice. The pattern only decides whether to ask the model.
MAX_QUESTION_PARTS = 3
MAX_DOCS_PER_PART = 3
_MAYBE_COMPOUND_RE = re.compile(
    r",\s*and\b|;|\?.+\?|\band\s+(?:also\s+)?(?:(?:from|by|to|on|until|in|with|for)\s+)?"
    r"(?:what|how|when|who|which|why|where)\b",
    re.IGNORECASE | re.DOTALL,
)

SPLIT_PROMPT = """You split a user question about NPCI UPI and RuPay circulars into its separate questions.
Split only when it asks about unrelated things that different circulars would answer. Keep it whole
when its parts are about one thing (a limit and its effective date, a comparison, a before and after).
Write each part so it can be understood on its own: keep product names, circular numbers, scheme
names and years it depends on. Add nothing the question does not say.

Return ONLY valid JSON:
{"questions": ["first question", "second question"]}"""


STAGE2_TREE_SEARCH_PROMPT = """You are performing PageIndex vectorless tree search inside an NPCI UPI or RuPay circular.
Given the user question and the document's hierarchical PageIndex tree (without raw text), select the node(s) most likely to contain the answer.
Select at most {max_nodes} nodes. Prefer specific child nodes over broad parent nodes when possible.

Return ONLY valid JSON:
{{
  "thinking": "Brief reasoning about which sections/pages contain the answer",
  "node_list": [
    {{"node_id": "<exact node_id from tree>", "reason": "..."}}
  ]
}}"""


class VectorlessRetriever:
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

    def _split_question(self, query: str) -> List[str]:
        """The separate questions in a compound one, else the question itself."""
        if not _MAYBE_COMPOUND_RE.search(query):
            return [query]
        try:
            result = self.llm.chat_json(
                messages=[{"role": "system", "content": SPLIT_PROMPT}, {"role": "user", "content": query}],
                model=self.config.llm.effective_query_model,
            )
        except Exception as exc:
            logger.warning("Splitting the question failed (%s); reading it whole", exc)
            return [query]
        found = result.get("questions") if isinstance(result, dict) else None
        if not isinstance(found, list):
            return [query]
        parts = [part.strip() for part in found if isinstance(part, str) and part.strip()]
        return parts if 2 <= len(parts) <= MAX_QUESTION_PARTS else [query]

    def _merge_parts(self, query: str, parts: List[str], results: List[RetrievalResult]) -> RetrievalResult:
        """One result for the whole question, taking from each part in turn."""
        def in_turn(lists, key):
            merged: Dict[Any, Any] = {}
            for rank in range(max((len(items) for items in lists), default=0)):
                for items in lists:
                    if rank < len(items):
                        merged.setdefault(key(items[rank]), items[rank])
            return list(merged.values())

        selected_docs = in_turn([r.selected_docs for r in results], lambda d: d["doc_id"])
        nodes = in_turn([r.retrieved_nodes for r in results], lambda n: (n.doc_id, n.node_id))

        # Each part's pages by circular; the circulars are then taken from each part
        # in turn, and fit_pages takes their pages in turn.
        per_part: List[List[List[Dict[str, Any]]]] = []
        for result in results:
            by_doc: Dict[str, List[Dict[str, Any]]] = {}
            for page in result.pages_context:
                by_doc.setdefault(page["doc_id"], []).append(page)
            per_part.append(list(by_doc.values()))
        doc_pages: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for rank in range(max((len(docs) for docs in per_part), default=0)):
            for docs in per_part:
                if rank < len(docs):
                    for page in docs[rank]:
                        doc_pages.setdefault(page["doc_id"], {}).setdefault(page["page_number"], page)
        pages_context = self._pack_pages_context(query, [list(pages.values()) for pages in doc_pages.values()])

        traces = [r.reasoning_trace for r in results]
        navigation: Dict[str, Any] = {}
        for trace in traces:
            for name, values in trace.get("navigation", {}).items():
                known = navigation.setdefault(name, [])
                known.extend(v for v in values if v not in known)
        stage2: Dict[str, Any] = {}
        for trace in traces:
            stage2.update(trace.get("stage2_tree_search", {}))
        return RetrievalResult(
            query=query,
            selected_docs=selected_docs,
            retrieved_nodes=nodes,
            pages_context=pages_context,
            reasoning_trace={
                "question_parts": parts,
                "navigation": navigation,
                "query_intent": {
                    "kind": "current_rule" if any(
                        t.get("query_intent", {}).get("kind") == "current_rule" for t in traces) else "topic",
                    "compare": any(t.get("query_intent", {}).get("compare") for t in traces),
                },
                "rule_registry": self.catalog.rule_context([d["doc_id"] for d in selected_docs]),
                "stage2_tree_search": stage2,
            },
        )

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

    def _collect_doc_pages(
        self, selections: List[tuple], entries_by_id: Dict[str, CatalogEntry]
    ) -> Tuple[List[RetrievedNode], List[List[Dict[str, Any]]]]:
        retrieved_nodes: List[RetrievedNode] = []
        doc_pages: List[List[Dict[str, Any]]] = []
        for doc_id, tree, selected_node_items in selections:
            # An annexure from a zip is named with the circular it is attached to.
            entry = entries_by_id.get(doc_id)
            label = citation_label(entry) if entry else tree.metadata.circular_number
            date = (entry.date if entry else "") or tree.metadata.date

            # Pages in the order the nodes were ranked, without repeats.
            page_order: List[int] = []
            available_pages = {page.page_number for page in tree.pages}
            for item in selected_node_items:
                if item.get("all_pages"):
                    for node in tree.structure:
                        retrieved_nodes.append(
                            RetrievedNode(
                                doc_id=doc_id,
                                circular_number=label,
                                filename=tree.metadata.filename,
                                node_id=node.node_id,
                                title=node.title,
                                start_index=node.start_index,
                                end_index=node.end_index,
                                reason=item.get("reason", ""),
                            )
                        )
                    page_order.extend(page.page_number for page in tree.pages)
                    continue
                node = tree.find_node(item["node_id"])
                if not node:
                    continue
                retrieved_nodes.append(
                    RetrievedNode(
                        doc_id=doc_id,
                        circular_number=label,
                        filename=tree.metadata.filename,
                        node_id=node.node_id,
                        title=node.title,
                        start_index=node.start_index,
                        end_index=node.end_index,
                        reason=item.get("reason", ""),
                    )
                )
                candidates = []
                if self._neighboring_pages_enabled and node.start_index > 1:
                    candidates.append(node.start_index - 1)
                candidates.extend(range(node.start_index, node.end_index + 1))
                if self._neighboring_pages_enabled:
                    candidates.append(node.end_index + 1)
                for p in candidates:
                    if p not in available_pages:
                        continue
                    if p not in page_order:
                        page_order.append(p)

            # Fallback if tree search returned no valid nodes: include page 1
            if not page_order and tree.pages:
                page_order.append(1)

            items: List[Dict[str, Any]] = []
            for pg in page_order:
                page_objs = tree.get_pages_text(pg, pg)
                if page_objs:
                    items.append(
                        {
                            "doc_id": doc_id,
                            "filename": tree.metadata.filename,
                            "circular_number": label,
                            "attached_to": entry.attached_to if entry else "",
                            "date": date,
                            "subject": tree.metadata.subject,
                            "page_number": pg,
                            "text": page_objs[0].text,
                        }
                    )
            doc_pages.append(items)
        return retrieved_nodes, doc_pages

    @property
    def _answer_reply_tokens(self) -> int:
        if self.config.llm.context_tokens >= LARGE_CONTEXT_TOKENS:
            return LARGE_ANSWER_REPLY_TOKENS
        return ANSWER_REPLY_TOKENS

    @property
    def _neighboring_pages_enabled(self) -> bool:
        return self.config.llm.context_tokens >= LARGE_CONTEXT_TOKENS

    def _pack_pages_context(
        self, query: str, doc_pages: List[List[Dict[str, Any]]], preferred_doc_ids: Optional[Set[str]] = None
    ) -> List[Dict[str, Any]]:
        answer_budget = char_budget(
            self.config.llm.context_tokens, ANSWER_SYSTEM_PROMPT, query, reply_tokens=self._answer_reply_tokens
        )
        if preferred_doc_ids:
            preferred_pages: List[Dict[str, Any]] = []
            remaining_doc_pages = []
            remaining_budget = answer_budget
            remaining_page_limit = self.config.retrieval.max_total_pages_in_context
            for pages in doc_pages:
                if not pages or pages[0]["doc_id"] not in preferred_doc_ids:
                    remaining_doc_pages.append(pages)
                    continue
                page_chars = sum(len(format_page_block(page)) + 2 for page in pages)
                if len(pages) <= remaining_page_limit and page_chars <= remaining_budget:
                    preferred_pages.extend(pages)
                    remaining_page_limit -= len(pages)
                    remaining_budget -= page_chars
                else:
                    remaining_doc_pages.append(pages)
            return preferred_pages + fit_pages(remaining_doc_pages, remaining_page_limit, remaining_budget)
        return fit_pages(doc_pages, self.config.retrieval.max_total_pages_in_context, answer_budget)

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

    def _search_selected(
        self, query: str, selected_docs: List[Dict[str, Any]], entries_by_id: Optional[Dict[str, CatalogEntry]] = None
    ):
        """Tree search in each selected circular: (selections, trace by doc_id)."""
        selections = []
        stage2_trace: Dict[str, Any] = {}
        for doc_sel in selected_docs:
            doc_id = doc_sel["doc_id"]
            try:
                tree = self.catalog.load_document_tree(doc_id)
            except FileNotFoundError:
                logger.warning("Selected doc_id '%s' not found on disk, skipping.", doc_id)
                continue
            entry = entries_by_id.get(doc_id) if entries_by_id else None
            if self._can_read_whole_document(query, tree, entry):
                selected_node_items = [{"node_id": "", "reason": "Entire short circular included", "all_pages": True}]
                tree_thinking = "The short circular fits in the available answer context; all pages were included."
            else:
                selected_node_items, tree_thinking = self._search_document_tree(query, tree)
            stage2_trace[doc_id] = {
                "circular_number": tree.metadata.circular_number,
                "thinking": tree_thinking,
                "selected_node_ids": [
                    "all-pages" if n.get("all_pages") else n["node_id"] for n in selected_node_items
                ],
            }
            selections.append((doc_id, tree, selected_node_items))
        return selections, stage2_trace

    def _can_read_whole_document(
        self, query: str, tree: DocumentTree, entry: Optional[CatalogEntry]
    ) -> bool:
        if not self._neighboring_pages_enabled or not tree.pages:
            return False
        page_numbers = sorted(page.page_number for page in tree.pages)
        page_count = tree.metadata.page_count or len(page_numbers)
        if page_numbers != list(range(1, page_count + 1)):
            return False
        if page_count > self.config.retrieval.max_total_pages_in_context:
            return False

        answer_budget = char_budget(
            self.config.llm.context_tokens, ANSWER_SYSTEM_PROMPT, query, reply_tokens=self._answer_reply_tokens
        )
        label = citation_label(entry) if entry else tree.metadata.circular_number
        date = ((entry.date if entry else "") or tree.metadata.date) or "N/A"
        total_chars = sum(
            len(format_page_block({
                "circular_number": label or tree.metadata.filename,
                "date": date,
                "filename": tree.metadata.filename,
                "page_number": page.page_number,
                "text": page.text,
            })) + 2
            for page in tree.pages
        )
        return total_chars <= answer_budget

    def _search_document_tree(
        self, query: str, tree: DocumentTree
    ) -> tuple[List[Dict[str, Any]], str]:
        """Traverse a single circular's PageIndex tree using LLM reasoning."""
        skeleton = tree.get_tree_skeleton()
        if not skeleton:
            return [], "Empty tree structure"

        # If document is very short (<= 2 nodes), return all nodes without an extra LLM call
        if len(skeleton) <= 2 and all(not n.get("nodes") for n in skeleton):
            return [
                {"node_id": n["node_id"], "reason": "Short circular; included full tree"}
                for n in skeleton
            ], "Short circular included directly"

        sys_prompt = STAGE2_TREE_SEARCH_PROMPT.format(max_nodes=self.config.retrieval.max_nodes_per_doc)
        header = (
            f"User Question: {query}\n\n"
            f"Document: {tree.metadata.circular_number} ({tree.metadata.filename})\n"
            f"Subject: {tree.metadata.subject}\n\n"
        )
        budget = char_budget(
            self.config.llm.context_tokens, sys_prompt, header, reply_tokens=STAGE2_REPLY_TOKENS
        )
        user_prompt = header + "PageIndex Tree:\n" + fit_skeleton(skeleton, budget)

        try:
            result = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.config.llm.effective_query_model,
            )
        except Exception as exc:
            logger.warning("Stage 2 tree search failed (%s); using bounded tree fallback", exc)
            nodes = [
                {"node_id": str(node["node_id"]), "reason": "Selected by bounded tree fallback"}
                for node in skeleton[: self.config.retrieval.max_nodes_per_doc]
            ]
            return nodes, "LLM unavailable; selected the top PageIndex nodes as a bounded fallback."

        thinking = result.get("thinking", "") if isinstance(result, dict) else ""
        raw_nodes = result.get("node_list", []) if isinstance(result, dict) else []
        valid_nodes = [
            {"node_id": str(item["node_id"]), "reason": item.get("reason", "")}
            for item in raw_nodes
            if isinstance(item, dict) and item.get("node_id")
        ]
        return valid_nodes[: self.config.retrieval.max_nodes_per_doc], thinking


def drop_copies(doc_ids: List[str], entries_by_id: Dict[str, Any]) -> List[str]:
    """doc_ids without second copies of one circular: the same product, number and
    subject, indexed twice from two downloads (OC 234 of 2026-27 is listed twice on
    the NPCI website). A copy would take a slot and a share of the answer step's pages."""
    seen = set()
    result = []
    for doc_id in doc_ids:
        entry = entries_by_id.get(doc_id)
        key = None
        if entry and has_own_number(entry.circular_number):
            key = (entry.product, re.sub(r"\W+", "", entry.circular_number.lower()),
                   re.sub(r"\W+", "", (entry.subject or "").lower()))
        if key in seen:
            continue
        if key:
            seen.add(key)
        result.append(doc_id)
    return result


def pick_series_year(
    doc_ids: List[str], entries_by_id: Dict[str, Any], years: set
) -> Tuple[List[str], Dict[str, str]]:
    """doc_ids with each yearly document replaced by the year the question names, and
    which chosen document each replaces.

    Two chosen years of one document become one, so the slot of the other is free.
    When the question names no year, the choice is left as it is: the years of a
    document hold nearly the same text, and the one chosen may be the one whose
    PageIndex tree names the section asked about (an evaluation run that read the
    newest year instead lost a benefit-table answer the older FAQ gave).
    """
    if not years:
        return list(doc_ids), {}
    result: List[str] = []
    replaced: Dict[str, str] = {}
    for doc_id in doc_ids:
        entry = entries_by_id.get(doc_id)
        target = doc_id
        if entry and entry.series_doc_ids:
            members = [doc_id] + [d for d in entry.series_doc_ids if d in entries_by_id]
            in_year = [d for d in members if entries_by_id[d].financial_year in years]
            target = doc_id if doc_id in in_year else (in_year[0] if in_year else doc_id)
        if target in result:
            continue
        result.append(target)
        if target != doc_id and target not in doc_ids:
            replaced[target] = doc_id
    return result, replaced


def add_series_years(
    doc_ids: List[str], entries_by_id: Dict[str, Any], per_doc: int
) -> Tuple[List[str], Dict[str, str]]:
    """doc_ids with up to per_doc other years of each yearly document after it, and
    which chosen document brought each."""
    result: List[str] = []
    added: Dict[str, str] = {}
    for doc_id in doc_ids:
        if doc_id not in result:
            result.append(doc_id)
        entry = entries_by_id.get(doc_id)
        others = [d for d in (entry.series_doc_ids if entry else [])
                  if d in entries_by_id and d not in doc_ids and d not in result]
        for other in others[:per_doc]:
            result.append(other)
            added[other] = doc_id
    return result, added


def oldest_first_within_chains(
    pages: List[Dict[str, Any]], entries_by_id: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """The chosen pages with each chain (a circular, its addenda and other years)
    together and in financial-year then number order, so changes read forwards.
    Chains stay in the order they were first chosen; no page is added or dropped."""
    chain_of: Dict[str, int] = {}
    for number, doc_id in enumerate(dict.fromkeys(p["doc_id"] for p in pages)):
        if doc_id in chain_of:
            continue
        todo = [doc_id]
        while todo:
            current = todo.pop()
            if current in chain_of:
                continue
            chain_of[current] = number
            entry = entries_by_id.get(current)
            if entry:
                todo += list(entry.linked_doc_ids) + list(entry.series_doc_ids)

    def key(page: Dict[str, Any]):
        entry = entries_by_id.get(page["doc_id"])
        year = entry.financial_year if entry else ""
        number = (entry.circular_number if entry else "") or ""
        # "OC 94" sorts before its addendum "OC 94A".
        match = re.search(r"(\d+)\s*([A-Z])?(?![\w])", number.split("/20")[0])
        order = (int(match.group(1)), match.group(2) or "") if match else (0, "")
        return (chain_of[page["doc_id"]], fy.sort_key(year) if year else fy.sort_key(fy.UNDATED),
                order, page["doc_id"], page["page_number"])

    return sorted(pages, key=key)


def add_linked(
    doc_ids: List[str], entries_by_id: Dict[str, Any], per_doc: int, limit: int
) -> Tuple[List[str], Dict[str, str]]:
    """doc_ids with each one's linked circulars placed right after it, and which
    chosen circular brought each added one.

    Each circular brings at most per_doc linked ones (they are stored newest first).
    One already chosen further down moves up next to it. When the list grows past
    limit, added circulars are dropped from the end; the chosen ones are kept.
    """
    result: List[str] = []
    linked_from: Dict[str, str] = {}
    for doc_id in doc_ids:
        if doc_id not in result:
            result.append(doc_id)
        entry = entries_by_id.get(doc_id)
        brought = 0
        for linked in (entry.linked_doc_ids if entry else []):
            if brought == per_doc:
                break
            if linked in result or linked not in entries_by_id:
                continue
            result.append(linked)
            if linked not in doc_ids:
                linked_from[linked] = doc_id
            brought += 1
    while len(result) > limit:
        drop = next((d for d in reversed(result) if d in linked_from), result[-1])
        result.remove(drop)
        linked_from.pop(drop, None)
    return result, linked_from


def char_budget(context_tokens: int, *texts: str, reply_tokens: int) -> int:
    """Characters left for the variable part of a prompt after fixed texts and the reply."""
    used = sum(len(text) for text in texts) / CHARS_PER_TOKEN
    tokens = context_tokens - used - reply_tokens - PROMPT_OVERHEAD_TOKENS
    return max(0, int(tokens * CHARS_PER_TOKEN))


def _clip_summaries(nodes: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    clipped = []
    for node in nodes:
        item = {k: v for k, v in node.items() if k not in ("summary", "nodes")}
        summary = node.get("summary") or ""
        if limit > 0 and summary:
            item["summary"] = summary if len(summary) <= limit else summary[:limit].rsplit(" ", 1)[0] + "\u2026"
        if node.get("nodes"):
            item["nodes"] = _clip_summaries(node["nodes"], limit)
        clipped.append(item)
    return clipped


def fit_skeleton(skeleton: List[Dict[str, Any]], budget_chars: int) -> str:
    """Tree JSON for Stage 2, shortening node summaries until it fits budget_chars.

    Most trees fit as indented JSON. For the few large ones, compact JSON is used and
    summaries are cut step by step, down to titles and page ranges only.
    """
    text = json.dumps(skeleton, indent=2, ensure_ascii=False)
    if len(text) <= budget_chars:
        return text
    compact = {"ensure_ascii": False, "separators": (",", ":")}
    text = json.dumps(skeleton, **compact)
    for limit in (240, 160, 100, 60, 0):
        if len(text) <= budget_chars:
            break
        text = json.dumps(_clip_summaries(skeleton, limit), **compact)
    return text


def fit_pages(
    doc_pages: List[List[Dict[str, Any]]], max_pages: int, budget_chars: int
) -> List[Dict[str, Any]]:
    """Choose the pages the answer step will see.

    Takes pages in turn from each selected circular (first page of each, then the
    second of each, ...), so one long circular cannot crowd out the others, and
    stops at max_pages or when the answer prompt would exceed budget_chars. A page
    that does not fit is skipped; if not even the first page fits, it is cut to fit.
    Chosen pages are returned grouped by circular in the order they were chosen, then by page.
    """
    chosen: List[tuple[int, int, Dict[str, Any]]] = []
    used = 0
    depth = max((len(pages) for pages in doc_pages), default=0)
    for round_no in range(depth):
        for doc_no, pages in enumerate(doc_pages):
            if len(chosen) >= max_pages:
                break
            if round_no >= len(pages):
                continue
            page = pages[round_no]
            size = len(format_page_block(page)) + 2
            if used + size > budget_chars:
                if chosen:
                    continue
                keep = max(0, len(page["text"]) - (size - budget_chars))
                page = {**page, "text": page["text"][:keep]}
                size = len(format_page_block(page)) + 2
            chosen.append((doc_no, page["page_number"], page))
            used += size
    chosen.sort(key=lambda item: (item[0], item[1]))
    return [page for _, _, page in chosen]
