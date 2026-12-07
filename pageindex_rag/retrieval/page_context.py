"""Collecting the chosen pages and fitting them in the context window."""

from typing import Any, Dict, List, Optional, Set, Tuple

from ..answering.answerer import ANSWER_SYSTEM_PROMPT, format_page_block
from ..catalog.labels import citation_label
from ..config import LARGE_CONTEXT_TOKENS
from ..models import CatalogEntry, RetrievedNode
from ..common.token_budget import char_budget


ANSWER_REPLY_TOKENS = 600
# With a large context, a whole amendment chain is read and long answers
# (tables, timelines) have room.
LARGE_ANSWER_REPLY_TOKENS = 2000


class PageContextMixin:
    """Part of VectorlessRetriever: collecting the chosen pages and fitting them in the context window."""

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
