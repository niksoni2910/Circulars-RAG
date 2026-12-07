"""Catalog service: the index of circulars, their links, terms and rules."""

from .labels import (
    ARCHIVE_NUMBER_MATCH,
    has_own_number,
    entry_circular_keys,
    citation_label,
    guide_label,
    archive_circular,
)
from .linking import own_circular_key, link_addenda, series_title_words, link_series
from .store import CATALOG_SCHEMA_VERSION, entry_subtopics, PageIndexCatalog
from .term_index import (
    INDEX_NAME,
    INDEX_VERSION,
    MAX_DOCS_PER_TERM,
    MAX_INDEX_DOCS,
    stem,
    index_words,
    IndexHit,
    TermIndex,
    tree_fingerprint,
    load_term_index,
)
from .rule_registry import (
    RELATION_TYPES,
    VERIFICATION_STATES,
    CIRCULAR_STATUSES,
    RuleRegistry,
    extract_relationship_candidates,
)
