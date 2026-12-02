"""Grounded answer synthesis with circular & page citations."""

from typing import List, Dict, Any

from .config import PipelineConfig
from .llm_client import LLMClient
from .models import RetrievalResult


ANSWER_SYSTEM_PROMPT = """You are an expert assistant for NPCI UPI and RuPay regulatory and operational circulars.
Answer the user's question strictly using the retrieved circular pages provided below.

Guidelines:
1. Be accurate, concise, and structured (use bullet points or tables for limits, timelines, or rules).
2. Always cite the exact Circular Number, Date (if available), and Page Number inline, e.g. [NPCI/UPI/OC No. 192/2023-24, p. 1].
3. If an addendum or later circular modifies/supersedes an earlier circular in the context, explicitly highlight the latest effective rule and timeline.
4. If the retrieved pages do not contain enough information to answer the question, state clearly what is missing instead of guessing.
5. For tables, keep every value attached to its exact row label. Do not shift values between transaction, daily, and monthly limits. If OCR makes a mapping uncertain, state the uncertainty rather than guessing."""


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

        context_blocks = []
        citations: List[Dict[str, Any]] = []
        seen_citations = set()

        for page_item in retrieval.pages_context:
            circ = page_item.get("circular_number") or page_item["filename"]
            date = page_item.get("date") or "N/A"
            pg = page_item["page_number"]
            context_blocks.append(
                f"=== Circular: {circ} | Date: {date} | File: {page_item['filename']} | Page {pg} ===\n"
                f"{page_item['text']}"
            )
            cite_key = (page_item["doc_id"], pg)
            if cite_key not in seen_citations:
                seen_citations.add(cite_key)
                citations.append(
                    {
                        "doc_id": page_item["doc_id"],
                        "circular_number": circ,
                        "date": date,
                        "filename": page_item["filename"],
                        "page_number": pg,
                    }
                )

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
        except Exception as exc:
            excerpt = "\n\n".join(context_blocks[:3])
            answer_text = (
                "The local LLM is unavailable, so a synthesized answer could not be generated. "
                "The relevant retrieved pages are shown below for manual review:\n\n" + excerpt
            )
            import logging
            logging.getLogger(__name__).warning("Grounded answer synthesis failed (%s)", exc)
        return answer_text, citations
