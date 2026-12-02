"""Two-stage vectorless PageIndex reasoning retriever."""

import json
import logging
from typing import List, Dict, Any, Set

from .config import PipelineConfig
from .llm_client import LLMClient
from .catalog import PageIndexCatalog
from .models import CatalogEntry, DocumentTree, RetrievedNode, RetrievalResult

logger = logging.getLogger(__name__)


STAGE1_CATALOG_PROMPT = """You are a vectorless document router for NPCI UPI and RuPay regulatory circulars.
Given a user question and the Circulars Catalog below, identify which circular(s) are most likely to contain the answer.
Pay special attention to:
- Exact circular numbers (e.g. OC 192, OC 141A)
- Addendums or amendments (e.g. if an addendum updates an earlier circular, select BOTH!)
- Subject, summary, and topic relevance.
- Related circulars listed in the catalog when an amendment or reference is relevant.

Select at most {max_docs} circulars.

Return ONLY valid JSON. Do not include overall reasoning; give each selected item a brief reason of at most 12 words:
{{
  "selected_docs": [
    {{"doc_id": "<exact doc_id from catalog>", "reason": "<brief relevance reason>"}}
  ]
}}"""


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
        pages_context: List[Dict[str, Any]] = []
        stage2_trace: Dict[str, Any] = {}
        total_pages_added = 0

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

            # Collect unique page numbers from selected nodes
            page_nums: Set[int] = set()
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
                    page_nums.add(p)

            # Fallback if tree search returned no valid nodes: include page 1
            if not page_nums and tree.pages:
                page_nums.add(1)

            for pg in sorted(page_nums):
                if total_pages_added >= self.config.retrieval.max_total_pages_in_context:
                    break
                page_objs = tree.get_pages_text(pg, pg)
                if page_objs:
                    pages_context.append(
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
                    total_pages_added += 1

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
        """Select relevant circulars from the catalog using LLM reasoning (batched if large)."""
        valid_ids = {e.doc_id for e in entries}

        # Quickly route across the corpus tree on CPU, then ask the local model
        # to reason over the likely leaves. Fall back to the full catalog when
        # lexical routing found no useful signal, preserving recall.
        shortlisted, confidence = self.catalog.shortlist(query, limit=batch_size)
        if confidence >= 0.25 and shortlisted and len(shortlisted) < len(entries):
            shortlist_ids = {e.doc_id for e in shortlisted}
            selected, thinking = self._select_docs_batch(query, shortlisted, shortlist_ids)
            trace = "Corpus tree CPU shortlist ({}/{} documents, confidence {:.2f}).".format(
                len(shortlisted), len(entries), confidence
            )
            if thinking:
                trace += " " + thinking
            return selected, trace

        if len(entries) <= batch_size:
            selected, thinking = self._select_docs_batch(query, entries, valid_ids)
            return selected, thinking or "Matched the question against circular numbers, subjects, and summaries."

        # Map-reduce over catalog batches when corpus is large
        candidates: List[Dict[str, Any]] = []
        thinking_parts: List[str] = []
        for i in range(0, len(entries), batch_size):
            batch = entries[i : i + batch_size]
            batch_sel, batch_think = self._select_docs_batch(query, batch, valid_ids)
            candidates.extend(batch_sel)
            if batch_think:
                thinking_parts.append(batch_think)

        # Reduce winners in bounded batches too; a single final prompt containing
        # every batch winner can exceed Ollama's default 4K context.
        while len(candidates) > self.config.retrieval.max_docs_to_retrieve:
            candidate_ids = {c["doc_id"] for c in candidates}
            candidate_entries = [e for e in entries if e.doc_id in candidate_ids]
            reduced: List[Dict[str, Any]] = []
            for i in range(0, len(candidate_entries), batch_size):
                batch_sel, batch_think = self._select_docs_batch(
                    query, candidate_entries[i : i + batch_size], candidate_ids
                )
                reduced.extend(batch_sel)
                if batch_think:
                    thinking_parts.append(batch_think)
            # Every selection call returns at most max_docs, so this loop shrinks
            # large candidate sets until the final shortlist fits one prompt.
            candidates = reduced

        trace = " | ".join(thinking_parts)
        if not trace:
            trace = "Catalog screened in bounded batches and the shortlist reduced to the requested documents."
        return candidates, trace

    def _select_docs_batch(
        self, query: str, entries: List[CatalogEntry], valid_ids: Set[str]
    ) -> tuple[List[Dict[str, Any]], str]:
        catalog_text = self.catalog.format_for_llm(entries)
        sys_prompt = STAGE1_CATALOG_PROMPT.format(max_docs=self.config.retrieval.max_docs_to_retrieve)
        user_prompt = f"User Question: {query}\n\nCirculars Catalog ({len(entries)} documents):\n{catalog_text}"

        try:
            result = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.config.llm.effective_query_model,
                max_tokens=512,
            )
        except Exception as exc:
            logger.warning("Stage 1 document selection failed (%s); using CPU shortlist", exc)
            selected = [
                {"doc_id": entry.doc_id, "reason": "Selected by corpus catalog lexical routing"}
                for entry in entries[: self.config.retrieval.max_docs_to_retrieve]
            ]
            return selected, "LLM unavailable; used corpus-tree and lexical routing fallback."

        thinking = result.get("thinking", "") if isinstance(result, dict) else ""
        raw_selected = result.get("selected_docs", []) if isinstance(result, dict) else []
        selected = [
            {"doc_id": item["doc_id"], "reason": item.get("reason", "")}
            for item in raw_selected
            if isinstance(item, dict) and item.get("doc_id") in valid_ids
        ]
        return selected[: self.config.retrieval.max_docs_to_retrieve], thinking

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
        user_prompt = (
            f"User Question: {query}\n\n"
            f"Document: {tree.metadata.circular_number} ({tree.metadata.filename})\n"
            f"Subject: {tree.metadata.subject}\n\n"
            f"PageIndex Tree:\n{json.dumps(skeleton, indent=2, ensure_ascii=False)}"
        )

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
