"""Grounded answer synthesis with circular & page citations."""

import logging
import re
from typing import List, Dict, Any, Tuple, Set

from ..common.circular_ids import circular_keys
from ..config import PipelineConfig
from ..common.llm_client import LLMClient
from ..models import RetrievalResult

logger = logging.getLogger(__name__)


ANSWER_SYSTEM_PROMPT = """You are an expert assistant for NPCI UPI and RuPay regulatory and operational circulars.
Answer the user's question strictly using the retrieved circular pages provided below.

Guidelines:
1. Be accurate, concise, and structured (use bullet points or tables for limits, timelines, or rules).
2. Always cite the page inline with the Circular field of its page header copied in full, and the Page Number, e.g. [NPCI/UPI/OC No. 192/2023-24, p. 1]. A document attached to a circular (an annexure or user manual) has its own page numbers, so cite it with its whole label, e.g. [Annexure C - Claim form 2019-20 (attached to NPCI/2019-20/RuPay/003), p. 3], never with the circular number alone.
3. If an addendum or later circular modifies/supersedes an earlier circular in the context, explicitly highlight the latest effective rule and timeline.
4. If the retrieved pages do not contain enough information to answer the question, state clearly what is missing instead of guessing.
5. Treat the verified relationship registry as the only evidence for amendment, supersession, withdrawal, and current-version claims. A later date alone does not establish that a circular replaces an earlier rule.
6. An `amends` relationship may affect only the recorded scope. Preserve the earlier requirement outside that scope; do not describe the whole circular as superseded unless the registry explicitly says `supersedes`.
7. For questions asking what is current or applicable, if no verified status or relationship evidence is provided, state that current applicability could not be verified. You may still summarize the retrieved circular's stated requirement.
8. For tables, keep every value attached to its exact row label. Do not shift values between transaction, daily, and monthly limits. If OCR makes a mapping uncertain, state the uncertainty rather than guessing.
9. Never use prior knowledge to fill missing circular-specific details. If the retrieved pages do not contain enough evidence to answer, begin with "I could not verify this from the circular pages retrieved." and state clearly what is missing."""


COMPARISON_INSTRUCTION = (
    "This question compares circulars or asks how something changed. Give a table in date order, "
    "oldest first, with one row per circular: date, circular, what it states, and a citation. "
    "Say what differs between rows. If an earlier or later version is not in the pages, say so; "
    "do not infer that one replaces another from its date."
)

# Start of the answer returned when the LLM could not produce one. The evaluation
# uses it to tell a page dump from a generated answer.
ANSWER_FALLBACK_PREFIX = "The local LLM is unavailable, so a synthesized answer could not be generated."
ABSTENTION_PREFIX = "I could not verify this from the circular pages retrieved."
_INSUFFICIENT_EVIDENCE_RE = re.compile(
    r"(?:^I could not verify this from the circular pages retrieved|"
    r"\b(?:do not contain enough information|not mentioned in the retrieved|not found in the retrieved|"
    r"cannot be verified from the retrieved|no information (?:is )?provided in the retrieved)\b)",
    re.IGNORECASE,
)


def format_page_block(page_item: Dict[str, Any]) -> str:
    """One retrieved page as it appears in the answer prompt."""
    circ = page_item.get("circular_number") or page_item["filename"]
    date = page_item.get("date") or "N/A"
    return (
        f"=== Circular: {circ} | Date: {date} | File: {page_item['filename']} | Page {page_item['page_number']} ===\n"
        f"{page_item['text']}"
    )


_CITATION = re.compile(r"\[([^\[\]]+?),\s*(p{1,2}\.?\s*\d+[^\[\]]*)\]", re.IGNORECASE)
_CITED_PAGE = re.compile(r"\d+")
_PAGE_RANGE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")
_MAX_EXPANDED_RANGE = 50


def _norm_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").replace(r"\_", "_").lower())


def _expand_cited_pages(page_expr: str) -> List[int]:
    """Parse page numbers and ranges (e.g. 'pp. 2-4, 7') in appearance order."""
    pages: List[int] = []
    consumed = page_expr
    for m in _PAGE_RANGE.finditer(page_expr):
        start, end = int(m.group(1)), int(m.group(2))
        if 1 <= start <= end and (end - start) <= _MAX_EXPANDED_RANGE:
            for p in range(start, end + 1):
                if p not in pages:
                    pages.append(p)
        consumed = consumed.replace(m.group(0), " ", 1)
    for m in _CITED_PAGE.finditer(consumed):
        p = int(m.group(0))
        if p >= 1 and p not in pages:
            pages.append(p)
    return pages


def _match_page_items(cited_label: str, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Resolve a cited circular/filename label against the pages in context."""
    cleaned = re.sub(r"\s+", " ", cited_label.replace(r"\_", "_")).strip()
    lowered = cleaned.lower()

    exact = [
        item for item in pages
        if re.sub(r"\s+", " ", (item.get("circular_number") or "")).strip().lower() == lowered
        or re.sub(r"\s+", " ", (item.get("filename") or "")).strip().lower() == lowered
    ]
    if exact:
        return exact

    normed = _norm_label(cleaned)
    if normed:
        norm_matches = [
            item for item in pages
            if _norm_label(item.get("circular_number") or "") == normed
            or _norm_label(item.get("filename") or "") == normed
        ]
        if norm_matches:
            return norm_matches

    keys = circular_keys(cleaned)
    if keys:
        key_matches = [
            item for item in pages
            if keys & (circular_keys(item.get("circular_number") or "") | circular_keys(item.get("filename") or ""))
        ]
        distinct_docs = {item["doc_id"] for item in key_matches}
        if len(distinct_docs) == 1:
            return key_matches
    return []


def extract_cited_pages(
    answer_text: str, pages: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Validate inline citations in answer_text against retrieved pages.

    Returns (valid_citations, invalid_citation_strings). Only citations whose
    circular and page number both exist in ``pages`` are returned in ``valid_citations``.
    """
    valid: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int]] = set()
    invalid: List[str] = []

    for match in _CITATION.finditer(answer_text or ""):
        raw_cite = match.group(0)
        label, page_expr = match.group(1).strip(), match.group(2)
        matched_items = _match_page_items(label, pages)
        page_nums = _expand_cited_pages(page_expr)
        if not matched_items or not page_nums:
            if raw_cite not in invalid:
                invalid.append(raw_cite)
            continue

        by_page = {item["page_number"]: item for item in matched_items}
        missing_pages = [p for p in page_nums if p not in by_page]
        if missing_pages and raw_cite not in invalid:
            invalid.append(raw_cite)

        for p in page_nums:
            item = by_page.get(p)
            if not item:
                continue
            cite_key = (item["doc_id"], item["page_number"])
            if cite_key not in seen:
                seen.add(cite_key)
                valid.append(
                    {
                        "doc_id": item["doc_id"],
                        "circular_number": item.get("circular_number") or item["filename"],
                        "date": item.get("date") or "N/A",
                        "filename": item["filename"],
                        "page_number": item["page_number"],
                    }
                )
    return valid, invalid


def strip_invalid_citations(answer_text: str, invalid_citations: List[str]) -> str:
    """Remove unverified inline citation brackets that do not match retrieved context."""
    cleaned = answer_text
    for raw in invalid_citations:
        cleaned = cleaned.replace(f" {raw}", "").replace(raw, "")
    return re.sub(r" {2,}", " ", cleaned).strip()


def is_abstention_or_insufficient(answer_text: str) -> bool:
    """True when the answer reports missing or unverifiable evidence."""
    return bool(_INSUFFICIENT_EVIDENCE_RE.search((answer_text or "").strip()))


def relabel_attachment_citations(answer_text: str, pages: List[Dict[str, Any]]) -> str:
    """Point citations of attachment pages at the attachment, not its circular.

    A small model often cites a page of an annexure or user manual with only the
    number of the circular it is attached to, e.g. [NPCI/RuPay/OC-39/FY 25-26, p. 6]
    for page 6 of the 12-page OC 039 user manual, when the circular itself has 2
    pages. When the cited pages are not pages of that circular in the context but
    are all pages of exactly one of its attachments, the citation is rewritten
    with the attachment's label. Otherwise it is left as written.
    """
    pages_of: Dict[str, set] = {}
    attachments_of: Dict[str, List[str]] = {}
    for item in pages:
        label = item.get("circular_number") or item["filename"]
        pages_of.setdefault(label, set()).add(item["page_number"])
        parent = item.get("attached_to")
        if parent and label not in attachments_of.setdefault(parent, []):
            attachments_of[parent].append(label)

    def fix(match: "re.Match") -> str:
        cited, page_text = match.group(1).strip(), match.group(2)
        numbers = {int(n) for n in _CITED_PAGE.findall(page_text)}
        if cited not in attachments_of or numbers & pages_of.get(cited, set()):
            return match.group(0)
        holders = [a for a in attachments_of[cited] if numbers <= pages_of[a]]
        if len(holders) != 1:
            return match.group(0)
        return f"[{holders[0]}, {page_text}]"

    return _CITATION.sub(fix, answer_text)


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
            registry_context = retrieval.reasoning_trace.get("rule_registry", {})
            registry_lines = ["Verified circular relationship registry:"]
            for doc_id, status in registry_context.get("statuses", {}).items():
                registry_lines.append(
                    f"- {doc_id}: status={status.get('status')}; "
                    f"verification={status.get('verification_status')}; "
                    f"effective_date={status.get('effective_date') or 'not recorded'}; "
                    f"evidence={status.get('evidence_source') or 'not recorded'} "
                    f"{status.get('evidence_filename') or ''} "
                    f"page={status.get('evidence_page') or 'not recorded'}"
                )
            for relation in registry_context.get("relationships", []):
                registry_lines.append(
                    f"- {relation.get('source_id')} {relation.get('relation_type')} "
                    f"{relation.get('related_id')}; scope={relation.get('scope') or 'not specified'}; "
                    f"verification={relation.get('verification_status')}; "
                    f"effective_date={relation.get('effective_date') or 'not recorded'}; "
                    f"evidence={relation.get('evidence_source') or 'not recorded'} "
                    f"{relation.get('evidence_filename') or ''} "
                    f"page={relation.get('evidence_page') or 'not recorded'}"
                )
            if registry_context.get("unverified_selected"):
                registry_lines.append(
                    "- No verified status or amendment relationship is recorded for: "
                    + ", ".join(registry_context["unverified_selected"])
                )
            if retrieval.reasoning_trace.get("query_intent", {}).get("kind") == "current_rule":
                registry_lines.append(
                    "- This is a current-rule question. Do not infer current applicability from date order."
                )
            if retrieval.reasoning_trace.get("query_intent", {}).get("compare"):
                registry_lines.append("\n" + COMPARISON_INSTRUCTION)
            user_prompt = (
                f"Question: {query}\n\n"
                f"Retrieved Circular Pages:\n\n" + "\n\n".join(context_blocks)
                + "\n\n" + "\n".join(registry_lines)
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
        answer_text = relabel_attachment_citations(answer_text, pages)
        if answer_text.startswith(ANSWER_FALLBACK_PREFIX):
            return answer_text, [
                {
                    "doc_id": page_item["doc_id"],
                    "circular_number": page_item.get("circular_number") or page_item["filename"],
                    "date": page_item.get("date") or "N/A",
                    "filename": page_item["filename"],
                    "page_number": page_item["page_number"],
                }
                for page_item in pages
            ]

        citations, invalid_citations = extract_cited_pages(answer_text, pages)
        if invalid_citations:
            available = ", ".join(
                f"[{p.get('circular_number') or p['filename']}, p. {p['page_number']}]"
                for p in pages
            )
            repair_prompt = (
                f"{user_prompt}\n\n"
                f"Previous Draft:\n{answer_text}\n\n"
                f"Validation Error: These citations are NOT in the retrieved pages: "
                f"{', '.join(invalid_citations)}.\n"
                f"Allowed citations are strictly: {available}.\n"
                "Revise the answer so every claim uses only allowed citations, or remove "
                "claims that are not supported by the retrieved pages."
            )
            try:
                repaired = self.llm.chat(
                    messages=[
                        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                        {"role": "user", "content": repair_prompt},
                    ],
                    model=self.config.llm.effective_query_model,
                )
                repaired = relabel_attachment_citations(repaired, pages)
                repaired_citations, repaired_invalid = extract_cited_pages(repaired, pages)
                answer_text = strip_invalid_citations(repaired, repaired_invalid) if repaired_invalid else repaired
                citations = repaired_citations
            except Exception as exc:
                logger.warning("Citation repair call failed (%s); stripping invalid citations", exc)
                answer_text = strip_invalid_citations(answer_text, invalid_citations)

        return answer_text, citations
