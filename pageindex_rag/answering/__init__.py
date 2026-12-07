"""Answering service: a grounded, cited answer from retrieved pages."""

from .answerer import (
    ANSWER_SYSTEM_PROMPT,
    COMPARISON_INSTRUCTION,
    ANSWER_FALLBACK_PREFIX,
    ABSTENTION_PREFIX,
    format_page_block,
    extract_cited_pages,
    strip_invalid_citations,
    is_abstention_or_insufficient,
    relabel_attachment_citations,
    GroundedAnswerer,
)
