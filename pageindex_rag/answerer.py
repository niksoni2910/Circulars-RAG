"""Grounded answer synthesis with circular & page citations."""

import logging
from typing import List, Dict, Any

from .config import PipelineConfig
from .llm_client import LLMClient
from .models import RetrievalResult

logger = logging.getLogger(__name__)


ANSWER_SYSTEM_PROMPT = """You are an expert assistant for NPCI UPI and RuPay regulatory and operational circulars.
Answer the user's question strictly using the retrieved circular pages provided below.

Guidelines:
1. Be accurate, concise, and structured (use bullet points or tables for limits, timelines, or rules).
2. Always cite the exact Circular Number, Date (if available), and Page Number inline, e.g. [NPCI/UPI/OC No. 192/2023-24, p. 1].
3. If an addendum or later circular modifies/supersedes an earlier circular in the context, explicitly highlight the latest effective rule and timeline.
4. If the retrieved pages do not contain enough information to answer the question, state clearly what is missing instead of guessing.
5. For tables, keep every value attached to its exact row label. Do not shift values between transaction, daily, and monthly limits. If OCR makes a mapping uncertain, state the uncertainty rather than guessing."""


# Start of the answer returned when the LLM could not produce one. The evaluation
# uses it to tell a page dump from a generated answer.
ANSWER_FALLBACK_PREFIX = "The local LLM is unavailable, so a synthesized answer could not be generated."


def format_page_block(page_item: Dict[str, Any]) -> str:
    """One retrieved page as it appears in the answer prompt."""
    circ = page_item.get("circular_number") or page_item["filename"]
    date = page_item.get("date") or "N/A"
    return (
        f"=== Circular: {circ} | Date: {date} | File: {page_item['filename']} | Page {page_item['page_number']} ===\n"
        f"{page_item['text']}"
    )


def _is_context_error(exc: Exception) -> bool:
    return "context length" in str(exc).lower()


class GroundedAnswerer:
    """Generates a cited answer from PageIndex-retrieved circular pages."""

    def __init__(self, config: PipelineConfig, llm_client: LLMClient):
        self.config = config
        self.llm = llm_client

    def answer(self, query: str, retrieval: RetrievalResult) -> tuple[str, List[Dict[str, Any]]]:
        if not retrieval.pages_context:
            return (
                "No relevant circular pages were retrieved for your query. "
                "Please check that circulars are indexed or rephrase your question.",
                [],
            )

        pages = list(retrieval.pages_context)
        while True:
            context_blocks = [format_page_block(page_item) for page_item in pages]
            user_prompt = (
                f"Question: {query}\n\n"
                f"Retrieved Circular Pages:\n\n" + "\n\n".join(context_blocks)
            )
            try:
                answer_text = self.llm.chat(
                    messages=[
                        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=self.config.llm.effective_query_model,
                )
                break
            except Exception as exc:
                if _is_context_error(exc) and len(pages) > 1:
                    # The size estimate was too low for these pages; drop the last quarter.
                    pages = pages[: max(1, (len(pages) * 3) // 4)]
                    logger.warning("Answer prompt over the context length; retrying with %d page(s)", len(pages))
                    continue
                excerpt = "\n\n".join(context_blocks[:3])
                answer_text = (
                    ANSWER_FALLBACK_PREFIX + " "
                    "The relevant retrieved pages are shown below for manual review:\n\n" + excerpt
                )
                logger.warning("Grounded answer synthesis failed (%s)", exc)
                break

        citations: List[Dict[str, Any]] = []
        seen_citations = set()
        for page_item in pages:
            cite_key = (page_item["doc_id"], page_item["page_number"])
            if cite_key not in seen_citations:
                seen_citations.add(cite_key)
                citations.append(
                    {
                        "doc_id": page_item["doc_id"],
                        "circular_number": page_item.get("circular_number") or page_item["filename"],
                        "date": page_item.get("date") or "N/A",
                        "filename": page_item["filename"],
                        "page_number": page_item["page_number"],
                    }
                )
        return answer_text, citations
