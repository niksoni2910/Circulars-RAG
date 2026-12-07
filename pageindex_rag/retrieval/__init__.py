"""Retrieval service: from a question to the pages that answer it."""

from .question_parts import MAX_QUESTION_PARTS, MAX_DOCS_PER_PART, SPLIT_PROMPT, QuestionPartsMixin
from .tree_search import (
    STAGE2_REPLY_TOKENS,
    STAGE2_TREE_SEARCH_PROMPT,
    TreeSearchMixin,
    fit_skeleton,
)
from .page_context import (
    ANSWER_REPLY_TOKENS,
    LARGE_ANSWER_REPLY_TOKENS,
    PageContextMixin,
    fit_pages,
)
from .selection import (
    MAX_LINKED_PER_DOC,
    MAX_LINKED_EXTRA,
    MAX_RULE_LINKED_EXTRA,
    LARGE_MAX_LINKED_PER_DOC,
    LARGE_MAX_LINKED_EXTRA,
    MAX_COMPARISON_YEARS,
    is_comparison,
    drop_copies,
    pick_series_year,
    add_series_years,
    oldest_first_within_chains,
    add_linked,
)
from .retriever import VectorlessRetriever
