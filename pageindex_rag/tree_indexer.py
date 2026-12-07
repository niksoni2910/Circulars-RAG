"""PageIndex hierarchical tree builder for circular PDFs (vectorless)."""

import re
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from .config import PipelineConfig
from .llm_client import LLMClient
from .models import PageContent, PageNode, CircularMetadata, DocumentTree
from .pdf_extractor import extract_pdf_pages, extract_circular_metadata
from .topics import infer_product, normalize_product

logger = logging.getLogger(__name__)


TREE_GENERATION_SYSTEM_PROMPT = """You are a PageIndex document structuring expert for financial and regulatory circulars such as NPCI UPI and RuPay circulars.
Your job is to convert a document's pages into a hierarchical PageIndex tree (JSON) so an LLM can navigate it without vector embeddings.

Rules:
1. Every page is wrapped in <physical_index_N> ... </physical_index_N> where N is the 1-based physical page number.
2. Identify logical sections, subsections, and annexures (e.g., Header & Subject, Background / Purpose, Key Directives / Limits / Rules, Compliance & Timelines, Annexure A/B, etc.).
3. Each node MUST have:
   - "title": clear, descriptive section title
   - "start_index": integer 1-based start page
   - "end_index": integer 1-based end page (>= start_index)
   - "summary": concise 1-3 sentence summary capturing key rules, limits, entities, dates, or tables in this section
   - "nodes": list of child nodes (can be empty [])
4. Cover all pages from 1 to {page_count} without gaps.
5. Also extract/refine circular metadata:
   - "circular_number": official circular number (e.g. "NPCI/UPI/OC No. 192/2023-24")
   - "date": issue date
   - "subject": official subject line
   - "doc_description": 2-3 sentence overall summary of what this circular mandates and who it applies to.

Return ONLY valid JSON with this exact schema:
{{
  "circular_number": "...",
  "date": "...",
  "subject": "...",
  "doc_description": "...",
  "structure": [
    {{
      "title": "...",
      "start_index": 1,
      "end_index": 1,
      "summary": "...",
      "nodes": []
    }}
  ]
}}"""


TREE_CONTINUE_SYSTEM_PROMPT = """You are continuing a PageIndex hierarchical tree for a long circular/manual.
You are given the sections found so far and the next batch of pages wrapped in <physical_index_N> ... </physical_index_N>.

Rules:
1. Describe ONLY the pages in this batch. Every start_index and end_index must lie within the batch's page range.
2. Do NOT repeat sections that were found earlier.
3. If the first page(s) of this batch continue the last section found so far, return a node for those pages with EXACTLY the same title as that section.
4. Cover every page of the batch.

Return ONLY valid JSON:
{{
  "structure": [
    {{
      "title": "...",
      "start_index": <int>,
      "end_index": <int>,
      "summary": "...",
      "nodes": []
    }}
  ]
}}"""


NODE_SUMMARY_PROMPT = """Write a complete, concise summary of this NPCI UPI or RuPay circular section in full sentences.
Include each actionable rule, limit, amount or percentage, code (including MCC), date or deadline,
applicability condition, exception, and key defined term present in the section. Preserve exact values
and negations. Describe relevant table labels with their values. Use only the supplied text; do not infer
or omit a fact because it appears elsewhere. Use as many sentences as needed, and end with complete
sentence punctuation. Never use an ellipsis or stop mid-sentence.

Section Title: {title}
Content (Pages {start_index}-{end_index}):
{text}

Return ONLY the summary text (no preamble)."""


SECTION_TITLE_PROMPT = """Below are pages {start_index}-{end_index} of an NPCI UPI or RuPay document ("{document}"), from its part titled "{parent}".
These pages were split off by page count, so their title says nothing about what is on them.
Write a title and a summary that name what these pages contain: the specific rules, the tables and
what their rows list, limits, percentages, amounts, dates, codes, questions answered and forms,
so a reader can tell from the title and summary alone whether an answer is on these pages.

Return ONLY valid JSON:
{{"title": "<at most 12 words>", "summary": "<2-3 sentences>"}}"""

# Titles of sections split off by page count (_split_large_nodes, _build_heuristic, a
# failed multi-pass batch): "Annexure B (pp. 8-12)", "Subject (Pages 6-10)", "Pages 3-4".
PAGE_RANGE_TITLE_RE = re.compile(r"\((?:pp\.|Pages)\s*\d+\s*-\s*\d+\)\s*$|^Pages\s+\d+\s*-\s*\d+$")
TREE_INDEX_REPLY_TOKENS = 800
SECTION_RETITLE_REPLY_TOKENS = 300
NODE_SUMMARY_REPLY_TOKENS = 500
NODE_SUMMARY_RETRY_TOKENS = 4000
NODE_SUMMARY_CHUNK_CHARS = 6000
DOC_DESC_REPLY_TOKENS = 300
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


def page_range_nodes(nodes: List[PageNode], parent: str = "") -> List[Tuple[PageNode, str]]:
    """(node, parent title) of every section whose title is only a page range."""
    found = []
    for node in nodes:
        if PAGE_RANGE_TITLE_RE.search(node.title):
            found.append((node, parent))
        found += page_range_nodes(node.nodes, node.title)
    return found


def _validated_summary(text: str, label: str) -> str:
    summary = re.sub(r"\s+", " ", text or "").strip()
    if not summary or summary.endswith(("...", "\u2026")) or not re.search(r"[.!?][\"')\]]*$", summary):
        ending = summary[-120:] if summary else "<empty>"
        raise ValueError(f"LLM returned an empty or incomplete summary for {label}; ending={ending!r}")
    return summary


def _split_summary_text(text: str, limit: int) -> List[str]:
    if limit <= 0:
        raise ValueError("Summary chunk size must be positive")
    remaining = text.strip()
    chunks = []
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit)
        if split_at < limit // 2:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class PageIndexTreeBuilder:
    """Builds a PageIndex DocumentTree from a circular PDF."""

    def __init__(self, config: PipelineConfig, llm_client: Optional[LLMClient] = None):
        self.config = config
        self.llm = llm_client

    def resummarize_tree(self, tree: DocumentTree) -> None:
        """Refresh summaries from stored page text without changing the tree structure."""
        if self.llm is None:
            raise RuntimeError("An LLM client is required to refresh summaries.")
        if not tree.structure:
            raise ValueError(f"No sections to summarize for {tree.metadata.doc_id}")

        def refresh(nodes: List[PageNode]) -> None:
            for node in nodes:
                node.summary = self._generate_node_summary_llm(node, tree.pages)
                refresh(node.nodes)

        refresh(tree.structure)
        tree.metadata.doc_description = self._generate_doc_description_llm(
            tree.metadata, tree.structure, tree.pages, strict=True
        )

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
        return tree

    # ------------------------------------------------------------------
    # LLM-based PageIndex Tree Construction
    # ------------------------------------------------------------------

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
        from .retriever import char_budget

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

    def retitle_page_ranges(self, tree: DocumentTree) -> int:
        """Give each section split off by page count a title and summary from its pages,
        written by the LLM. Returns how many sections changed; a section the LLM gives no
        title for keeps its page-range title (and is tried again on the next run)."""
        changed = 0
        document = tree.metadata.subject or tree.metadata.filename
        for node, parent in page_range_nodes(tree.structure):
            prompt = SECTION_TITLE_PROMPT.format(
                start_index=node.start_index, end_index=node.end_index, document=document,
                parent=re.sub(PAGE_RANGE_TITLE_RE, "", parent).strip() or document,
            )
            budget = max(1200, self._index_budget_chars(prompt, reply_tokens=SECTION_RETITLE_REPLY_TOKENS))
            text = "\n\n".join(
                f"[page {p.page_number}]\n{p.text}" for p in tree.pages
                if node.start_index <= p.page_number <= node.end_index
            )[:budget]
            if not text.strip():
                continue
            try:
                result = self.llm.chat_json(
                    messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                    model=self.config.llm.effective_index_model,
                    max_tokens=300,
                )
            except Exception as exc:
                logger.warning("Could not retitle '%s' of %s: %s", node.title, tree.metadata.filename, exc)
                continue
            title = re.sub(r"\s+", " ", str(result.get("title", "") if isinstance(result, dict) else "")).strip()
            title = PAGE_RANGE_TITLE_RE.sub("", title).strip(" -:")
            summary = re.sub(r"\s+", " ", str(result.get("summary", ""))).strip() if isinstance(result, dict) else ""
            if not title:
                continue
            node.title = title
            if summary:
                node.summary = summary
            changed += 1
        return changed

    def _enrich_node_summaries_llm(self, nodes: List[PageNode], pages: List[PageContent]) -> None:
        for node in nodes:
            if not node.summary:
                raw_section_text = "\n\n".join(
                    p.text for p in pages if node.start_index <= p.page_number <= node.end_index
                )
                prompt_stub = NODE_SUMMARY_PROMPT.format(
                    title=node.title,
                    start_index=node.start_index,
                    end_index=node.end_index,
                    text="",
                )
                budget = max(1200, self._index_budget_chars(prompt_stub, reply_tokens=NODE_SUMMARY_REPLY_TOKENS))
                section_text = raw_section_text[:budget]
                if section_text.strip():
                    try:
                        node.summary = self.llm.chat(
                            messages=[
                                {
                                    "role": "user",
                                    "content": NODE_SUMMARY_PROMPT.format(
                                        title=node.title,
                                        start_index=node.start_index,
                                        end_index=node.end_index,
                                        text=section_text,
                                    ),
                                }
                            ],
                            model=self.config.llm.effective_index_model,
                            max_tokens=NODE_SUMMARY_REPLY_TOKENS,
                        )
                    except Exception as exc:
                        logger.warning("Failed to summarize node '%s': %s", node.title, exc)
                        node.summary = section_text[:200].replace("\n", " ")
            if node.nodes:
                self._enrich_node_summaries_llm(node.nodes, pages)

    def _generate_node_summary_llm(self, node: PageNode, pages: List[PageContent]) -> str:
        section_pages = [
            page for page in pages if node.start_index <= page.page_number <= node.end_index
        ]
        raw_section_text = "\n\n".join(
            f"[Page {page.page_number}]\n{page.text}" for page in section_pages
        )
        if not raw_section_text.strip():
            raise ValueError(f"No extracted page text for section '{node.title}'")

        prompt = NODE_SUMMARY_PROMPT.format(
            title=node.title,
            start_index=node.start_index,
            end_index=node.end_index,
            text="",
        )
        retry_note = (
            "\nYour previous response was incomplete. Rewrite the whole summary as complete "
            "sentences, retaining the exact rules, values, codes, and exceptions."
        )
        retry_tokens = min(
            NODE_SUMMARY_RETRY_TOKENS,
            max(1000, self.config.llm.context_tokens // 4),
        )
        budget = self._index_budget_chars(
            prompt, retry_note, reply_tokens=retry_tokens
        )
        if len(raw_section_text) > budget:
            raise ValueError(
                f"Section '{node.title}' needs {len(raw_section_text)} input characters, "
                f"but the configured context leaves room for {budget}"
            )
        messages = [{
            "role": "user",
            "content": NODE_SUMMARY_PROMPT.format(
                title=node.title,
                start_index=node.start_index,
                end_index=node.end_index,
                text=raw_section_text,
            ),
        }]
        result = self.llm.chat(
            messages=messages,
            model=self.config.llm.effective_index_model,
            max_tokens=NODE_SUMMARY_REPLY_TOKENS,
        )
        try:
            return _validated_summary(result, f"section '{node.title}'")
        except ValueError:
            messages[-1]["content"] += retry_note
            result = self.llm.chat(
                messages=messages,
                model=self.config.llm.effective_index_model,
                max_tokens=retry_tokens,
            )
            try:
                return _validated_summary(result, f"section '{node.title}'")
            except ValueError:
                return self._generate_chunked_node_summary(node, raw_section_text, prompt)

    def _generate_chunked_node_summary(
        self, node: PageNode, source_text: str, prompt: str
    ) -> str:
        context_tokens = self.config.llm.context_tokens
        chunk_reply_tokens = min(2000, max(700, context_tokens // 16))
        chunk_retry_tokens = min(
            NODE_SUMMARY_RETRY_TOKENS,
            max(1000, context_tokens // 4),
        )
        chunk_chars = min(
            NODE_SUMMARY_CHUNK_CHARS,
            self._index_budget_chars(prompt, reply_tokens=chunk_retry_tokens),
        )
        if chunk_chars <= 0:
            raise ValueError(f"No context budget remains to summarize section '{node.title}'")

        chunks = _split_summary_text(source_text, chunk_chars)
        summaries = []
        for number, chunk in enumerate(chunks, 1):
            messages = [{
                "role": "user",
                "content": NODE_SUMMARY_PROMPT.format(
                    title=f"{node.title} (excerpt {number} of {len(chunks)})",
                    start_index=node.start_index,
                    end_index=node.end_index,
                    text=chunk,
                ),
            }]
            result = self.llm.chat(
                messages=messages,
                model=self.config.llm.effective_index_model,
                max_tokens=chunk_reply_tokens,
            )
            try:
                summaries.append(_validated_summary(result, f"excerpt {number} of section '{node.title}'"))
            except ValueError:
                messages[-1]["content"] += (
                    "\nRewrite the entire excerpt summary as complete sentences. Do not truncate it."
                )
                result = self.llm.chat(
                    messages=messages,
                    model=self.config.llm.effective_index_model,
                    max_tokens=chunk_retry_tokens,
                )
                summaries.append(
                    _validated_summary(result, f"excerpt {number} of section '{node.title}'")
                )
        return " ".join(summaries)

    def _generate_doc_description_llm(
        self,
        metadata: CircularMetadata,
        nodes: List[PageNode],
        pages: List[PageContent],
        strict: bool = False,
    ) -> str:
        def outline_lines(section_nodes: List[PageNode], summary_limit: int) -> List[str]:
            lines = []
            for node in section_nodes:
                summary = re.sub(r"\s+", " ", node.summary or "").strip()
                if summary_limit and len(summary) > summary_limit:
                    summary = summary[:summary_limit].rsplit(" ", 1)[0] + " [excerpt]"
                lines.append(
                    f"- {node.title} (p.{node.start_index}-{node.end_index}): {summary}"
                )
                lines.extend(outline_lines(node.nodes, summary_limit))
            return lines

        prompt_base = (
            "Write a concise 2-4 sentence description of this NPCI circular for a search catalog. "
            "Use the supplied section summaries to include distinctive searchable terms, exact "
            "limits, amounts, dates, codes, rules, and exceptions. Preserve negations. Use only "
            "the supplied information; do not infer. End with complete sentence punctuation.\n"
            f"Circular: {metadata.circular_number} | Date: {metadata.date} | Subject: {metadata.subject}\n"
            "Section summaries:\n"
        )
        outline_budget = self._index_budget_chars(prompt_base, reply_tokens=DOC_DESC_REPLY_TOKENS)
        outline = ""
        for summary_limit in (600, 300, 150, 75, 0):
            outline = "\n".join(outline_lines(nodes, summary_limit))
            if len(outline) <= outline_budget:
                break
        if len(outline) > outline_budget:
            raise ValueError(f"Section titles exceed the context budget for {metadata.doc_id}")
        prompt_head = prompt_base + outline + "\n"

        excerpt_budget = self._index_budget_chars(prompt_head, "First page excerpt:\n",
                                                  reply_tokens=DOC_DESC_REPLY_TOKENS)
        first_page = pages[0].text[:excerpt_budget] if pages and excerpt_budget > 0 else ""
        user_content = prompt_head + "\nFirst page excerpt:\n" + first_page
        try:
            result = self.llm.chat(
                messages=[
                    {
                        "role": "user",
                        "content": user_content,
                    }
                ],
                model=self.config.llm.effective_index_model,
                max_tokens=DOC_DESC_REPLY_TOKENS,
            )
            return _validated_summary(result, f"document description for {metadata.doc_id}")
        except Exception:
            if strict:
                raise
            return self._fallback_doc_description(metadata, pages)

    # ------------------------------------------------------------------
    # Heuristic / Offline PageIndex Tree Construction
    # ------------------------------------------------------------------

    def _build_heuristic(
        self,
        pages: List[PageContent],
        toc: List[List[Any]],
        metadata: CircularMetadata,
    ) -> List[PageNode]:
        page_count = len(pages)
        if toc:
            nodes = self._toc_to_nodes(toc, page_count)
            nodes = self._split_large_nodes(nodes, pages)
            self._fill_extractive_summaries(nodes, pages)
            return nodes

        # Detect major headings / annexures across pages
        heading_markers: List[Tuple[int, str]] = []
        annexure_re = re.compile(r"^(Annexure\s*[-–:]?\s*[A-Z0-9]+.*|Subject\s*[:\-].+)", re.IGNORECASE)
        numbered_re = re.compile(r"^(\d+\.\s+[A-Z][A-Za-z0-9 ,/\-()]{4,80})$")

        for p in pages:
            for line in p.text.splitlines():
                s = line.strip()
                if not s or len(s) > 120:
                    continue
                if annexure_re.match(s) or numbered_re.match(s):
                    heading_markers.append((p.page_number, s))
                    break  # max 1 primary marker per page for clean top-level nodes

        if len(heading_markers) >= 2:
            nodes: List[PageNode] = []
            # Ensure page 1 is covered if first marker is after page 1
            if heading_markers[0][0] > 1:
                nodes.append(
                    PageNode(
                        node_id="tmp",
                        title=metadata.subject or "Circular Header & Overview",
                        start_index=1,
                        end_index=heading_markers[0][0] - 1,
                    )
                )
            for idx, (pg, title) in enumerate(heading_markers):
                next_pg = heading_markers[idx + 1][0] - 1 if idx + 1 < len(heading_markers) else page_count
                end_pg = max(pg, next_pg)
                nodes.append(PageNode(node_id="tmp", title=title, start_index=pg, end_index=end_pg))
            nodes = self._split_large_nodes(nodes, pages)
            self._fill_extractive_summaries(nodes, pages)
            return nodes

        # Fallback: page-window grouping (respecting max_pages_per_node)
        step = max(1, self.config.indexing.max_pages_per_node)
        nodes = []
        for start in range(1, page_count + 1, step):
            end = min(page_count, start + step - 1)
            title = metadata.subject if start == 1 else f"{metadata.subject} (Pages {start}-{end})"
            nodes.append(PageNode(node_id="tmp", title=title, start_index=start, end_index=end))
        self._fill_extractive_summaries(nodes, pages)
        return nodes

    # ------------------------------------------------------------------
    # Tree Utilities (TOC conversion, splitting, normalization)
    # ------------------------------------------------------------------

    def _toc_to_nodes(self, toc: List[List[Any]], page_count: int) -> List[PageNode]:
        """Convert PyMuPDF flat TOC [[level, title, page], ...] into nested PageNodes."""
        if not toc:
            return []

        flat_entries = []
        for level, title, page in toc:
            pg = max(1, min(page_count, int(page)))
            flat_entries.append((int(level), str(title).strip() or f"Page {pg}", pg))

        # Compute end_index for each entry based on next entry at same or higher level
        enriched = []
        for i, (lvl, title, start_pg) in enumerate(flat_entries):
            end_pg = page_count
            for j in range(i + 1, len(flat_entries)):
                next_lvl, _, next_pg = flat_entries[j]
                if next_lvl <= lvl:
                    end_pg = max(start_pg, next_pg - 1) if next_pg > start_pg else start_pg
                    break
            enriched.append((lvl, title, start_pg, end_pg))

        root_nodes: List[PageNode] = []
        stack: List[Tuple[int, PageNode]] = []
        for lvl, title, start_pg, end_pg in enriched:
            node = PageNode(node_id="tmp", title=title, start_index=start_pg, end_index=end_pg)
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            if stack:
                stack[-1][1].nodes.append(node)
            else:
                root_nodes.append(node)
            stack.append((lvl, node))

        return root_nodes

    def _split_large_nodes(self, nodes: List[PageNode], pages: List[PageContent]) -> List[PageNode]:
        max_p = self.config.indexing.max_pages_per_node
        result: List[PageNode] = []
        for node in nodes:
            if node.nodes:
                node.nodes = self._split_large_nodes(node.nodes, pages)
                if (node.end_index - node.start_index + 1) > max_p:
                    # Pages of a large section that no child covers get their own
                    # page-range children, so tree search can still single them out.
                    covered = {
                        p for child in node.nodes for p in range(child.start_index, child.end_index + 1)
                    }
                    run: List[int] = []
                    for p in range(node.start_index, node.end_index + 2):
                        if p <= node.end_index and p not in covered and len(run) < max_p:
                            run.append(p)
                            continue
                        if run:
                            node.nodes.append(
                                PageNode(
                                    node_id="tmp",
                                    title=f"{node.title} (pp. {run[0]}-{run[-1]})",
                                    start_index=run[0],
                                    end_index=run[-1],
                                )
                            )
                        run = [p] if p <= node.end_index and p not in covered else []
                    node.nodes.sort(key=lambda child: (child.start_index, child.end_index))
                result.append(node)
            elif (node.end_index - node.start_index + 1) > max_p:
                # Split leaf node into child page-range subnodes
                for s in range(node.start_index, node.end_index + 1, max_p):
                    e = min(node.end_index, s + max_p - 1)
                    node.nodes.append(
                        PageNode(
                            node_id="tmp",
                            title=f"{node.title} (pp. {s}-{e})",
                            start_index=s,
                            end_index=e,
                        )
                    )
                result.append(node)
            else:
                result.append(node)
        return result

    def _fill_extractive_summaries(self, nodes: List[PageNode], pages: List[PageContent]) -> None:
        for node in nodes:
            if not node.summary:
                text = " ".join(
                    p.text for p in pages if node.start_index <= p.page_number <= node.end_index
                )
                clean = re.sub(r"\s+", " ", text).strip()
                node.summary = clean[:280] + ("..." if len(clean) > 280 else "")
            if node.nodes:
                self._fill_extractive_summaries(node.nodes, pages)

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

    def _fallback_doc_description(self, metadata: CircularMetadata, pages: List[PageContent]) -> str:
        head = re.sub(r"\s+", " ", pages[0].text).strip()[:300] if pages else ""
        prefix = f"{metadata.circular_number} ({metadata.date}): " if metadata.circular_number else ""
        return f"{prefix}{metadata.subject}. {head}".strip()


# ----------------------------------------------------------------------
# Structure repair for LLM-built trees
# ----------------------------------------------------------------------

_CONTINUED_RE = re.compile(r"\((?:cont(?:inued|d)?\.?)\)|\b(?:cont(?:inued|d)\.?)$", re.IGNORECASE)


def _title_key(title: str) -> str:
    """Comparable form of a section title: no "(continued)", case or punctuation."""
    title = _CONTINUED_RE.sub("", title)
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def clip_nodes(nodes: List[PageNode], first_page: int, last_page: int) -> List[PageNode]:
    """Clamp nodes (and their children) to a page range, dropping nodes outside it."""
    clipped: List[PageNode] = []
    for node in nodes:
        if node.end_index < first_page or node.start_index > last_page:
            continue
        node.start_index = max(node.start_index, first_page)
        node.end_index = min(node.end_index, last_page)
        node.nodes = clip_nodes(node.nodes, node.start_index, node.end_index)
        clipped.append(node)
    return clipped


def _combine(target: PageNode, other: PageNode) -> None:
    """Fold another description of the same pages into target."""
    if _title_key(other.title) not in _title_key(target.title):
        target.title = f"{target.title}; {other.title}"
    target.summary = _merge_summaries(target.summary, other.summary)


def _merge_summaries(first: str, second: str, limit: int = 600) -> str:
    if not second or second in first:
        return first
    if not first or first in second:
        return second
    return (first + " " + second)[:limit]


def clean_structure(
    nodes: List[PageNode], last_page: int, first_page: int = 1, fill_gaps: bool = True
) -> List[PageNode]:
    """Repair a list of sibling nodes so that they are ordered and do not overlap.

    - Nodes are clamped to [first_page, last_page] and sorted by page.
    - A node with the same title as the one before it, touching or overlapping
      it, is the same section split across batches: the two are merged.
    - A node lying entirely inside the one before it becomes its child, unless
      it repeats that node's title or one of its children's titles.
    - A node starting inside the one before it is moved to start after it.
    - With fill_gaps, pages between nodes join the preceding node, and the
      first and last nodes are stretched to the range's ends.

    Children are repaired the same way within their parent's pages, without
    gap filling.
    """
    nodes = clip_nodes(nodes, first_page, last_page)
    nodes.sort(key=lambda n: (n.start_index, -n.end_index))

    result: List[PageNode] = []
    for node in nodes:
        prev = result[-1] if result else None
        if prev is None:
            result.append(node)
            continue

        same_title = _title_key(node.title) == _title_key(prev.title)
        if same_title and node.start_index <= prev.end_index + 1:
            prev.end_index = max(prev.end_index, node.end_index)
            prev.summary = _merge_summaries(prev.summary, node.summary)
            prev.nodes.extend(node.nodes)
            continue

        if node.start_index <= prev.end_index:
            if node.start_index == prev.start_index and node.end_index == prev.end_index:
                # Two descriptions of the same pages (typically "Header and
                # Subject" plus the body on page 1): keep both titles and summaries.
                if not same_title:
                    _combine(prev, node)
                prev.nodes.extend(node.nodes)
                continue
            if node.end_index <= prev.end_index:
                child_titles = {_title_key(child.title) for child in prev.nodes}
                if not same_title and _title_key(node.title) not in child_titles:
                    prev.nodes.append(node)
                continue
            node.start_index = prev.end_index + 1
            node.nodes = clip_nodes(node.nodes, node.start_index, node.end_index)

        result.append(node)

    if fill_gaps and result:
        result[0].start_index = first_page
        for prev, node in zip(result, result[1:]):
            if node.start_index > prev.end_index + 1:
                prev.end_index = node.start_index - 1
        result[-1].end_index = max(result[-1].end_index, last_page)

        # Filling a gap can make two same-title sections adjacent (e.g. a header
        # on page 1 and its continuation on pages 3-4, with page 2 unlabelled).
        merged: List[PageNode] = []
        for node in result:
            prev = merged[-1] if merged else None
            if prev and _title_key(prev.title) == _title_key(node.title):
                prev.end_index = node.end_index
                prev.summary = _merge_summaries(prev.summary, node.summary)
                prev.nodes.extend(node.nodes)
            else:
                merged.append(node)
        result = merged

    for node in result:
        if node.nodes:
            # A child repeating its parent's title restates the parent; keep only
            # its own children.
            key = _title_key(node.title)
            flattened: List[PageNode] = []
            for child in node.nodes:
                if _title_key(child.title) == key:
                    flattened.extend(child.nodes)
                else:
                    flattened.append(child)
            node.nodes = clean_structure(
                flattened, node.end_index, node.start_index, fill_gaps=False
            )
            # A single child spanning the whole parent is another description of
            # the same pages: fold its title and summary into the parent.
            if (
                len(node.nodes) == 1
                and node.nodes[0].start_index == node.start_index
                and node.nodes[0].end_index == node.end_index
                and not node.nodes[0].nodes
            ):
                _combine(node, node.nodes[0])
                node.nodes = []
    return result
