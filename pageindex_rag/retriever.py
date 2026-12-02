"""Two-stage vectorless PageIndex reasoning retriever."""

import json
import logging
import re
from typing import List, Dict, Any, Optional, Set

from .config import PipelineConfig
from .llm_client import LLMClient
from .catalog import PageIndexCatalog
from .answerer import ANSWER_SYSTEM_PROMPT, format_page_block
from .models import CatalogEntry, DocumentTree, RetrievedNode, RetrievalResult

logger = logging.getLogger(__name__)


STAGE1_RATING_PROMPT = """You are a vectorless document router for NPCI UPI and RuPay regulatory circulars.
Rate how likely each numbered circular in the catalog is to contain the answer to the user question:
3 = very likely contains the answer
2 = may contain it (for example an addendum, an earlier or later version, or a closely related circular)
1 = same general area, unlikely to contain the answer
0 = unrelated
Judge each circular from its circular number, subject, summary, topics and related circulars.
A circular whose number is named in the question is rated 3. When an addendum updates an
earlier circular and either one is relevant, rate both.

Rate every circular in the catalog. Return ONLY valid JSON mapping each number to its rating, for example:
{"ratings": {"1": 0, "2": 3, "3": 2}}"""

# Circulars rated at least this are selected; below it they are used only when
# nothing reaches it.
STAGE1_MIN_RATING = 2

# Prompts are sized so prompt + reply fit the model's context window
# (config.llm.context_tokens). Measured on circular pages with gemma4:e4b, one
# token is 3.0-4.6 characters; the low end keeps the estimate on the safe side.
CHARS_PER_TOKEN = 3.0
STAGE1_REPLY_TOKENS = 220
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
    """
    Two-stage reasoning-based retriever (no embeddings, no vector DB):
      Stage 1: LLM reasons over CatalogEntry metadata/summaries -> selects relevant circulars
      Stage 2: LLM reasons over each circular's PageIndex tree -> selects relevant node_ids & pages
    """

    def __init__(self, config: PipelineConfig, llm_client: LLMClient, catalog: PageIndexCatalog):
        self.config = config
        self.llm = llm_client
        self.catalog = catalog

    def retrieve(self, query: str) -> RetrievalResult:
        entries = self.catalog.load_catalog()
        if not entries:
            raise ValueError(
                f"No indexed circulars found in {self.catalog.corpus_tree_path}. "
                "Run batch_index.py or pipeline.index_pdf() first."
            )

        # Stage 1: Document-level reasoning
        selected_docs, stage1_thinking = self._select_documents(query, entries)

        # Stage 2: Per-document PageIndex tree search
        retrieved_nodes: List[RetrievedNode] = []
        doc_pages: List[List[Dict[str, Any]]] = []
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

            # Pages in the order Stage 2 ranked their nodes, without repeats.
            page_order: List[int] = []
            for item in selected_node_items:
                node = tree.find_node(item["node_id"])
                if not node:
                    continue
                retrieved_nodes.append(
                    RetrievedNode(
                        doc_id=doc_id,
                        circular_number=tree.metadata.circular_number,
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
                            "circular_number": tree.metadata.circular_number,
                            "date": tree.metadata.date,
                            "subject": tree.metadata.subject,
                            "page_number": pg,
                            "text": page_objs[0].text,
                        }
                    )
            doc_pages.append(items)

        answer_budget = char_budget(
            self.config.llm.context_tokens,
            ANSWER_SYSTEM_PROMPT,
            query,
            reply_tokens=ANSWER_REPLY_TOKENS,
        )
        pages_context = fit_pages(
            doc_pages, self.config.retrieval.max_total_pages_in_context, answer_budget
        )

        return RetrievalResult(
            query=query,
            selected_docs=selected_docs,
            retrieved_nodes=retrieved_nodes,
            pages_context=pages_context,
            reasoning_trace={
                "stage1_thinking": stage1_thinking,
                "stage2_tree_search": stage2_trace,
            },
        )

    def _select_documents(
        self, query: str, entries: List[CatalogEntry], batch_size: int = 16
    ) -> tuple[List[Dict[str, Any]], str]:
        """Stage 1: choose circulars by having the LLM rate each candidate.

        The CPU shortlist narrows the corpus to batch_size candidates when it found a
        useful signal; otherwise every circular is rated in batches. Rating each
        candidate, instead of asking the model to pick a few, stops a small model
        from passing over a relevant circular once it has found one or two.
        """
        shortlisted, confidence = self.catalog.shortlist(query, limit=batch_size)
        if confidence >= 0.25 and shortlisted and len(shortlisted) < len(entries):
            candidates = shortlisted
            trace = "Corpus tree CPU shortlist ({}/{} documents, confidence {:.2f}).".format(
                len(shortlisted), len(entries), confidence
            )
        else:
            candidates = entries
            trace = "Rated the whole catalog ({} documents) in batches of {}.".format(len(entries), batch_size)

        ratings: List[int] = []
        failed_batches = 0
        batches = self._rating_batches(query, candidates, batch_size)
        for batch in batches:
            batch_entries = [candidates[i] for i, _ in batch]
            batch_ratings = self._rate_batch(query, batch_entries, [block for _, block in batch])
            if batch_ratings is None:
                failed_batches += 1
                # Fall back to the lexical order within this batch.
                batch_ratings = [
                    STAGE1_MIN_RATING if n < self.config.retrieval.max_docs_to_retrieve else 0
                    for n in range(len(batch))
                ]
            ratings.extend(batch_ratings)

        max_docs = self.config.retrieval.max_docs_to_retrieve
        selected = pick_rated(candidates, ratings, max_docs)
        if candidates is shortlisted and len(selected) < max_docs:
            # The lexical top match is right for most questions, and the small model
            # sometimes rates it 0; keep it when a slot is free.
            top = candidates[0].doc_id
            if top not in {item["doc_id"] for item in selected}:
                selected.append({"doc_id": top, "reason": f"Top of the CPU shortlist (rated {ratings[0]}/3)"})
        trace += " Rated in {} call(s); ratings in candidate order: {}.".format(
            len(batches), ",".join(str(r) for r in ratings)
        )
        if failed_batches:
            trace += f" LLM rating failed for {failed_batches} batch(es); used lexical order there."
        return selected, trace

    def _rating_batches(
        self, query: str, candidates: List[CatalogEntry], batch_size: int
    ) -> List[List[tuple[int, str]]]:
        """Group candidates into batches of at most batch_size that fit the context.

        Returns batches of (candidate index, catalog block).
        """
        budget = char_budget(
            self.config.llm.context_tokens,
            STAGE1_RATING_PROMPT,
            query,
            reply_tokens=STAGE1_REPLY_TOKENS,
        )
        blocks = self.catalog.format_blocks(candidates, with_doc_id=False)
        batches: List[List[tuple[int, str]]] = []
        current: List[tuple[int, str]] = []
        used = 0
        for index, block in enumerate(blocks):
            block = block[: max(200, budget - 8)]
            size = len(block) + 8  # "[nn] " label and newline
            if current and (len(current) >= batch_size or used + size > budget):
                batches.append(current)
                current, used = [], 0
            current.append((index, block))
            used += size
        if current:
            batches.append(current)
        return batches

    def _rate_batch(
        self, query: str, entries: List[CatalogEntry], blocks: Optional[List[str]] = None
    ) -> Optional[List[int]]:
        """Ask the LLM to rate each entry 0-3. Returns None when the call fails."""
        if blocks is None:
            blocks = self.catalog.format_blocks(entries, with_doc_id=False)
        catalog_text = "\n".join(f"[{n}] {block}" for n, block in enumerate(blocks, start=1))
        user_prompt = f"User Question: {query}\n\nCirculars Catalog ({len(entries)} documents):\n{catalog_text}"
        try:
            result = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": STAGE1_RATING_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.config.llm.effective_query_model,
                max_tokens=STAGE1_REPLY_TOKENS,
            )
        except Exception as exc:
            logger.warning("Stage 1 rating failed (%s); using CPU shortlist order", exc)
            return None
        return parse_ratings(result, entries)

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


def _to_rating(value: Any) -> Optional[int]:
    if isinstance(value, dict):
        value = value.get("rating", value.get("score"))
    try:
        return max(0, min(3, int(float(str(value).strip()))))
    except (TypeError, ValueError):
        return None


def _to_index(key: Any) -> Optional[int]:
    match = re.search(r"\d+", str(key))
    return int(match.group(0)) - 1 if match else None


def parse_ratings(result: Any, entries: List[CatalogEntry]) -> List[int]:
    """Read the Stage 1 ratings returned for numbered entries; unrated entries get 0.

    Accepts {"ratings": {"1": 3, ...}}, {"ratings": [3, 0, ...]},
    {"ratings": [{"n": 1, "rating": 3}, ...]} and the older
    {"selected_docs": [{"doc_id": ...}]} answer (selected entries count as 3).
    """
    ratings = [0] * len(entries)
    if not isinstance(result, dict):
        return ratings

    def put(index: Optional[int], value: Any) -> None:
        rating = _to_rating(value)
        if index is not None and 0 <= index < len(entries) and rating is not None:
            ratings[index] = rating

    raw = result.get("ratings")
    if isinstance(raw, dict):
        for key, value in raw.items():
            put(_to_index(key), value)
    elif isinstance(raw, list):
        for position, item in enumerate(raw):
            if isinstance(item, dict):
                key = item.get("n", item.get("number", item.get("id")))
                put(_to_index(key) if key is not None else position, item)
            else:
                put(position, item)

    positions = {entry.doc_id: i for i, entry in enumerate(entries)}
    for item in result.get("selected_docs") or []:
        if isinstance(item, dict) and item.get("doc_id") in positions:
            ratings[positions[item["doc_id"]]] = 3
    return ratings


def pick_rated(entries: List[CatalogEntry], ratings: List[int], max_docs: int) -> List[Dict[str, Any]]:
    """Choose up to max_docs entries, highest rating first, ties in candidate order.

    Entries rated STAGE1_MIN_RATING or more are chosen. When none are, up to half of
    max_docs rated 1 are used instead, and failing that the first candidate.
    """
    order = sorted(range(len(entries)), key=lambda i: (-ratings[i], i))
    chosen = [i for i in order if ratings[i] >= STAGE1_MIN_RATING][:max_docs]
    if not chosen:
        chosen = [i for i in order if ratings[i] >= 1][: max(1, max_docs // 2)]
    if not chosen and entries:
        chosen = [0]
    return [
        {"doc_id": entries[i].doc_id, "reason": f"Stage 1 rating {ratings[i]}/3 (candidate {i + 1})"}
        for i in chosen
    ]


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
    Chosen pages are returned grouped by circular in Stage 1 order, then by page.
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
