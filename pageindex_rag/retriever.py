"""Vectorless retrieval by reading: the agents.md library, then PageIndex trees.

    Question
      -> library/agents.md            product (skipped when the question names it)
      -> library/<product>/agents.md  one or two topics
      -> library/<product>/<topic>/agents.md   up to MAX_DOCS_TO_RETRIEVE circulars
      -> each circular's PageIndex tree        sections and page ranges
      -> the pages, for the grounded answer (answerer.py)

Every choice is made by the LLM reading markdown or a tree outline; nothing is
scored by keyword or vector. A circular named by number in the question ("OC 39")
is looked up directly, like a call number in a card catalog.
"""

import json
import logging
from typing import Any, Dict, List

from .answerer import ANSWER_SYSTEM_PROMPT, format_page_block
from .catalog import PageIndexCatalog, citation_label, entry_circular_keys
from .circular_ids import circular_keys
from .config import PipelineConfig
from .library import LibraryNavigator
from .llm_client import LLMClient
from .models import DocumentTree, RetrievedNode, RetrievalResult

logger = logging.getLogger(__name__)


# Prompts are sized so prompt + reply fit the model's context window
# (config.llm.context_tokens). Measured on circular pages with gemma4:e4b, one
# token is 3.0-4.6 characters; the low end keeps the estimate on the safe side.
CHARS_PER_TOKEN = 3.0
STAGE2_REPLY_TOKENS = 400
ANSWER_REPLY_TOKENS = 600
# Chat template and prompt framing not counted in the texts passed to char_budget.
PROMPT_OVERHEAD_TOKENS = 48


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

    @property
    def llm(self) -> LLMClient:
        return self._llm

    @llm.setter
    def llm(self, client: LLMClient) -> None:
        # The navigator reads the guides with the same client.
        self._llm = client
        self.navigator.llm = client

    def retrieve(self, query: str) -> RetrievalResult:
        entries = self.catalog.load_catalog()
        if not entries:
            raise ValueError(
                f"No indexed circulars found in {self.catalog.corpus_tree_path}. "
                "Run batch_index.py or pipeline.index_pdf() first."
            )
        entries_by_id = {entry.doc_id: entry for entry in entries}
        max_docs = self.config.retrieval.max_docs_to_retrieve

        # A circular named by number is read directly; navigation fills the rest.
        named_keys = circular_keys(query)
        named = [e.doc_id for e in entries if named_keys and named_keys & entry_circular_keys(e)][:max_docs]
        route = self.navigator.route(query)
        chosen, circular_steps = self.navigator.choose_circulars(query, route, max_docs)
        doc_ids = list(dict.fromkeys(named + chosen))[:max_docs]
        selected_docs = [
            {
                "doc_id": doc_id,
                "circular_number": entries_by_id[doc_id].circular_number if doc_id in entries_by_id else "",
                "reason": "named in the question" if doc_id in named else "chosen from its topic guide",
            }
            for doc_id in doc_ids
        ]
        in_topics = {
            entry.doc_id for entry in entries
            if any(entry.product == product and topic in entry.topics for product, topic, _ in route.topics)
        }

        selections, stage2_trace = self._search_selected(query, selected_docs)
        trace: Dict[str, Any] = {
            "navigation": {
                "products": route.products,
                "topics": [f"{product}/{topic}" for product, topic, _ in route.topics],
                "named_doc_ids": named,
                "candidate_doc_ids": sorted(in_topics | set(named)),
                "steps": route.steps + circular_steps,
            },
            "stage2_tree_search": stage2_trace,
        }

        retrieved_nodes: List[RetrievedNode] = []
        doc_pages: List[List[Dict[str, Any]]] = []
        for doc_id, tree, selected_node_items in selections:
            # An annexure from a zip is named with the circular it is attached to.
            entry = entries_by_id.get(doc_id)
            label = citation_label(entry) if entry else tree.metadata.circular_number
            date = (entry.date if entry else "") or tree.metadata.date

            # Pages in the order the nodes were ranked, without repeats.
            page_order: List[int] = []
            for item in selected_node_items:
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
                for p in range(node.start_index, node.end_index + 1):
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

        answer_budget = char_budget(
            self.config.llm.context_tokens, ANSWER_SYSTEM_PROMPT, query, reply_tokens=ANSWER_REPLY_TOKENS
        )
        pages_context = fit_pages(
            doc_pages, self.config.retrieval.max_total_pages_in_context, answer_budget
        )
        return RetrievalResult(
            query=query,
            selected_docs=selected_docs,
            retrieved_nodes=retrieved_nodes,
            pages_context=pages_context,
            reasoning_trace=trace,
        )

    def _search_selected(self, query: str, selected_docs: List[Dict[str, Any]]):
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
            selected_node_items, tree_thinking = self._search_document_tree(query, tree)
            stage2_trace[doc_id] = {
                "circular_number": tree.metadata.circular_number,
                "thinking": tree_thinking,
                "selected_node_ids": [n["node_id"] for n in selected_node_items],
            }
            selections.append((doc_id, tree, selected_node_items))
        return selections, stage2_trace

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
