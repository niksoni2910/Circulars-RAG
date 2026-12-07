"""Building a circular's page tree from its PDF."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional

from ..common.token_budget import char_budget
from ..config import PipelineConfig
from ..common.llm_client import LLMClient
from ..models import PageContent, PageNode, CircularMetadata, DocumentTree
from .pdf_extractor import extract_pdf_pages, extract_circular_metadata
from ..library.topics import infer_product, normalize_product
from .tree_prompts import (
    TREE_CONTINUE_SYSTEM_PROMPT,
    TREE_GENERATION_SYSTEM_PROMPT,
    TREE_INDEX_REPLY_TOKENS,
)
from .tree_cleanup import clean_structure, clip_nodes
from .summaries import SummaryMixin
from .heuristic_tree import HeuristicTreeMixin

logger = logging.getLogger(__name__)


MAX_CHARS_PER_PAGE_INDEX = 12000
_TAG_FRAMING_CHARS = 56


def _allocate_page_budgets(pages: List[PageContent], total_chars: int, cap: int = MAX_CHARS_PER_PAGE_INDEX) -> Dict[int, int]:
    """Distribute total_chars across pages so short pages free budget for dense pages."""
    if not pages:
        return {}
    usable = max(total_chars - _TAG_FRAMING_CHARS * len(pages), 400 * len(pages))
    remaining = usable
    ordered = sorted(pages, key=lambda p: len(p.text))
    budgets: Dict[int, int] = {}
    for idx, page in enumerate(ordered):
        left = len(ordered) - idx
        share = min(cap, max(400, remaining // left))
        used = min(len(page.text), share)
        budgets[page.page_number] = share
        remaining = max(0, remaining - used)
    return budgets


class PageIndexTreeBuilder(SummaryMixin, HeuristicTreeMixin):
    """Builds a PageIndex DocumentTree from a circular PDF."""

    def __init__(self, config: PipelineConfig, llm_client: Optional[LLMClient] = None):
        self.config = config
        self.llm = llm_client

    def build_from_pdf(
        self,
        pdf_path: Path,
        use_llm: Optional[bool] = None,
        product: Optional[str] = None,
    ) -> DocumentTree:
        """
        Extract pages from a PDF and build its PageIndex DocumentTree.

        Args:
            pdf_path: Path to the circular PDF.
            use_llm: Override whether to use LLM for tree/summary generation.
                     Defaults to True if llm_client is provided and configured.
            product: Optional NPCI product override; otherwise inferred from the path.
        """
        pages, toc = extract_pdf_pages(pdf_path)
        metadata = extract_circular_metadata(pdf_path, pages)
        metadata.product = normalize_product(product) if product else infer_product(str(pdf_path))

        if use_llm is None:
            should_use_llm = self.llm is not None and self.config.llm.is_configured
        else:
            should_use_llm = use_llm and self.llm is not None

        indexing_mode = "llm" if should_use_llm else "heuristic"

        if not pages:
            return DocumentTree(
                metadata=metadata,
                structure=[],
                pages=[],
                indexed_at=datetime.now(timezone.utc).isoformat(),
                indexing_mode=indexing_mode,
            )

        if should_use_llm:
            try:
                structure = self._build_with_llm(pages, toc, metadata)
            except Exception as exc:
                logger.warning(
                    "LLM tree generation failed for '%s' (%s); using heuristic fallback",
                    pdf_path.name,
                    exc,
                )
                structure = self._build_heuristic(pages, toc, metadata)
        else:
            structure = self._build_heuristic(pages, toc, metadata)

        # Normalize bounds and assign hierarchical node IDs
        structure = self._normalize_and_assign_ids(structure, len(pages))

        # Ensure doc_description is populated
        if not metadata.doc_description:
            metadata.doc_description = self._fallback_doc_description(metadata, pages)

        tree = DocumentTree(
            metadata=metadata,
            structure=structure,
            pages=pages,
            indexed_at=datetime.now(timezone.utc).isoformat(),
            indexing_mode=indexing_mode,
        )
        if should_use_llm:
            self.retitle_page_ranges(tree)
            if self.config.indexing.add_node_summary and tree.structure:
                self.resummarize_tree(tree, strict=False)
        return tree

    def _build_with_llm(
        self,
        pages: List[PageContent],
        toc: List[List[Any]],
        metadata: CircularMetadata,
    ) -> List[PageNode]:
        page_count = len(pages)

        # If PDF has rich embedded bookmarks, convert them first and enrich summaries
        if len(toc) >= 3:
            logger.info("Using embedded PDF TOC (%d entries) for %s", len(toc), metadata.filename)
            nodes = self._toc_to_nodes(toc, page_count)
            nodes = self._split_large_nodes(nodes, pages)
            if self.config.indexing.add_node_summary:
                self._enrich_node_summaries_llm(nodes, pages)
            if self.config.indexing.add_doc_description and not metadata.doc_description:
                metadata.doc_description = self._generate_doc_description_llm(metadata, nodes, pages)
            return nodes

        # Otherwise, use LLM to structure pages directly (PageIndex physical_index approach)
        if page_count <= 2:
            nodes = self._generate_tree_single_pass(pages, metadata)
        else:
            nodes = self._generate_tree_multi_pass(pages, metadata)

        # A small model often repeats sections, overlaps ranges or leaves gaps;
        # repair the structure so every page belongs to exactly one top-level node.
        nodes = clean_structure(nodes, page_count)
        nodes = self._split_large_nodes(nodes, pages)
        self._fill_extractive_summaries(nodes, pages)
        return nodes

    def _format_tagged_pages(
        self,
        pages: List[PageContent],
        max_chars_per_page: int = 6000,
        per_page_limits: Optional[Dict[int, int]] = None,
    ) -> str:
        parts = []
        for p in pages:
            limit = per_page_limits.get(p.page_number, max_chars_per_page) if per_page_limits else max_chars_per_page
            txt = p.text[:limit]
            parts.append(f"<physical_index_{p.page_number}>\n{txt}\n</physical_index_{p.page_number}>")
        return "\n\n".join(parts)

    def _index_budget_chars(self, *fixed_texts: str, reply_tokens: int) -> int:
        return char_budget(self.config.llm.context_tokens, *fixed_texts, reply_tokens=reply_tokens)

    def _generate_tree_single_pass(
        self, pages: List[PageContent], metadata: CircularMetadata
    ) -> List[PageNode]:
        sys_prompt = TREE_GENERATION_SYSTEM_PROMPT.format(page_count=len(pages))
        header = f"Filename: {metadata.filename}\nTotal Pages: {len(pages)}\n\n"
        budget = self._index_budget_chars(sys_prompt, header, reply_tokens=TREE_INDEX_REPLY_TOKENS)
        limits = _allocate_page_budgets(pages, budget)
        tagged_text = self._format_tagged_pages(pages, per_page_limits=limits)
        user_prompt = header + tagged_text

        result = self.llm.chat_json(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self.config.llm.effective_index_model,
        )

        # Update metadata if LLM extracted cleaner values
        if isinstance(result, dict):
            if result.get("circular_number"):
                metadata.circular_number = str(result["circular_number"]).strip()
            if result.get("date"):
                metadata.date = str(result["date"]).strip()
            if result.get("subject"):
                metadata.subject = str(result["subject"]).strip()
            if result.get("doc_description"):
                metadata.doc_description = str(result["doc_description"]).strip()
            raw_nodes = result.get("structure", [])
        elif isinstance(result, list):
            raw_nodes = result
        else:
            raw_nodes = []

        nodes = self._parse_raw_nodes(raw_nodes, len(pages))
        if not nodes:
            return self._build_heuristic(pages, [], metadata)
        return nodes

    def _generate_tree_multi_pass(
        self, pages: List[PageContent], metadata: CircularMetadata, batch_size: int = 2
    ) -> List[PageNode]:
        all_nodes: List[PageNode] = []
        first_batch = pages[:batch_size]
        all_nodes.extend(self._generate_tree_single_pass(first_batch, metadata))

        for start in range(batch_size, len(pages), batch_size):
            batch = pages[start : start + batch_size]
            first_page, last_page = batch[0].page_number, batch[-1].page_number
            existing_titles = [
                {"title": n.title, "start_index": n.start_index, "end_index": n.end_index}
                for n in all_nodes[-10:]
            ]
            last_title = all_nodes[-1].title if all_nodes else ""
            header = (
                f"Document: {metadata.filename} (Total {len(pages)} pages)\n"
                f"Previous sections: {existing_titles}\n"
                f"Last section so far: {last_title!r}\n\n"
                f"Next pages ({first_page}-{last_page}). Only describe pages "
                f"{first_page} to {last_page}:\n"
            )
            budget = self._index_budget_chars(
                TREE_CONTINUE_SYSTEM_PROMPT, header, reply_tokens=TREE_INDEX_REPLY_TOKENS
            )
            limits = _allocate_page_budgets(batch, budget)
            tagged_text = self._format_tagged_pages(batch, per_page_limits=limits)
            user_prompt = header + tagged_text
            try:
                result = self.llm.chat_json(
                    messages=[
                        {"role": "system", "content": TREE_CONTINUE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=self.config.llm.effective_index_model,
                )
                raw_nodes = result.get("structure", []) if isinstance(result, dict) else []
                parsed = self._parse_raw_nodes(raw_nodes, len(pages))
                # Keep only what falls inside this batch; the model may restate
                # earlier sections or run past the batch's last page.
                all_nodes.extend(clip_nodes(parsed, first_page, last_page))
            except Exception as exc:
                logger.warning("Multi-pass tree batch failed (%s), using heuristic fallback for pages %d-%d",
                               exc, batch[0].page_number, batch[-1].page_number)
                all_nodes.append(
                    PageNode(
                        node_id="tmp",
                        title=f"Pages {batch[0].page_number}-{batch[-1].page_number}",
                        start_index=batch[0].page_number,
                        end_index=batch[-1].page_number,
                        summary=batch[0].text[:250].replace("\n", " "),
                    )
                )

        return all_nodes

    def _parse_raw_nodes(self, raw_nodes: List[Dict[str, Any]], page_count: int) -> List[PageNode]:
        parsed: List[PageNode] = []
        for item in raw_nodes:
            if not isinstance(item, dict):
                continue
            try:
                start_i = max(1, min(page_count, int(item.get("start_index", 1))))
                end_i = max(start_i, min(page_count, int(item.get("end_index", start_i))))
                children = self._parse_raw_nodes(item.get("nodes", []) or [], page_count)
                parsed.append(
                    PageNode(
                        node_id="tmp",
                        title=str(item.get("title", f"Pages {start_i}-{end_i}")).strip(),
                        start_index=start_i,
                        end_index=end_i,
                        summary=str(item.get("summary", "")).strip(),
                        nodes=children,
                    )
                )
            except (TypeError, ValueError):
                continue
        return parsed

    def _normalize_and_assign_ids(self, nodes: List[PageNode], page_count: int) -> List[PageNode]:
        def _assign(items: List[PageNode], prefix: str = "") -> None:
            for idx, node in enumerate(items, start=1):
                node.start_index = max(1, min(page_count, node.start_index))
                node.end_index = max(node.start_index, min(page_count, node.end_index))
                node.node_id = f"{prefix}.{idx}" if prefix else f"{idx:04d}"
                if node.nodes:
                    _assign(node.nodes, node.node_id)

        _assign(nodes)
        return nodes
