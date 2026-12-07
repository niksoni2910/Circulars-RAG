"""Finding the sections of one circular that answer a question."""

import logging
import json
from typing import Any, Dict, List, Optional

from ..answering.answerer import ANSWER_SYSTEM_PROMPT, format_page_block
from ..catalog.labels import citation_label
from ..models import CatalogEntry, DocumentTree
from ..common.token_budget import char_budget

logger = logging.getLogger(__name__)


STAGE2_REPLY_TOKENS = 400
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


class TreeSearchMixin:
    """Part of VectorlessRetriever: finding the sections of one circular that answer a question."""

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
