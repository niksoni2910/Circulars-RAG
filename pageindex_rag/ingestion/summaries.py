"""Section titles, section summaries and the document description."""

import logging
import re
from typing import List, Tuple

from ..models import PageContent, PageNode, CircularMetadata, DocumentTree
from .tree_prompts import (
    DOC_DESC_REPLY_TOKENS,
    NODE_SUMMARY_CHUNK_CHARS,
    NODE_SUMMARY_PROMPT,
    NODE_SUMMARY_REPLY_TOKENS,
    NODE_SUMMARY_RETRY_TOKENS,
    SECTION_RETITLE_REPLY_TOKENS,
    SECTION_TITLE_PROMPT,
)

logger = logging.getLogger(__name__)


# Titles of sections split off by page count (_split_large_nodes, _build_heuristic, a
# failed multi-pass batch): "Annexure B (pp. 8-12)", "Subject (Pages 6-10)", "Pages 3-4".
PAGE_RANGE_TITLE_RE = re.compile(r"\((?:pp\.|Pages)\s*\d+\s*-\s*\d+\)\s*$|^Pages\s+\d+\s*-\s*\d+$")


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


class SummaryMixin:
    """Part of PageIndexTreeBuilder: section titles, section summaries and the document description."""

    def resummarize_tree(self, tree: DocumentTree, strict: bool = True) -> None:
        """Write summaries from page text without changing the tree structure.

        With strict, a summary that cannot be written raises. Without it (a circular
        being indexed), the summary the section already has is kept."""
        if self.llm is None:
            raise RuntimeError("An LLM client is required to refresh summaries.")
        if not tree.structure:
            raise ValueError(f"No sections to summarize for {tree.metadata.doc_id}")

        def refresh(nodes: List[PageNode]) -> None:
            for node in nodes:
                try:
                    node.summary = self._generate_node_summary_llm(node, tree.pages)
                except Exception as exc:
                    if strict:
                        raise
                    logger.warning("Kept the short summary of '%s' (%s)", node.title, exc)
                refresh(node.nodes)

        refresh(tree.structure)
        try:
            tree.metadata.doc_description = self._generate_doc_description_llm(
                tree.metadata, tree.structure, tree.pages, strict=True
            )
        except Exception as exc:
            if strict:
                raise
            logger.warning("Kept the short description of %s (%s)", tree.metadata.doc_id, exc)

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

    def _fallback_doc_description(self, metadata: CircularMetadata, pages: List[PageContent]) -> str:
        head = re.sub(r"\s+", " ", pages[0].text).strip()[:300] if pages else ""
        prefix = f"{metadata.circular_number} ({metadata.date}): " if metadata.circular_number else ""
        return f"{prefix}{metadata.subject}. {head}".strip()
