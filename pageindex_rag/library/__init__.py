"""Library service: topics, agents.md guides and navigation."""

from .guide_format import (
    GUIDE_NAME,
    RULES_START,
    RULES_END,
    NO_RULES,
    GENERATED_NOTE,
    PRODUCT_TITLES,
    PRODUCT_TOPICS,
    topic_slug,
    general_topic,
    product_topics,
    products_named,
    read_rules,
    read_choices,
    read_circulars,
    guide_for_prompt,
    topic_guide_parts,
    read_placements,
)
from .guide_writer import (
    DEFAULT_ROOT_RULES,
    DEFAULT_PRODUCT_RULES,
    RECENT_PER_TOPIC,
    SUMMARY_CHARS,
    one_line_summary,
    write_library,
)
from .prompts import (
    NAVIGATION_PROMPT,
    PLACEMENT_PROMPT,
    SUBTOPIC_PLACEMENT_PROMPT,
    CIRCULAR_PROMPT,
    INDEX_TERMS_PROMPT,
)
from .navigator import (
    MAX_PRODUCTS,
    MAX_TOPICS,
    MAX_SUBTOPICS,
    NAVIGATION_REPLY_TOKENS,
    MAX_INDEX_TERMS,
    Route,
    LibraryNavigator,
    parse_numbers,
)
from .topics import (
    UPI_TOPIC_KEYWORDS,
    RUPAY_TOPIC_KEYWORDS,
    TOPIC_KEYWORDS,
    SUBTOPIC_KEYWORDS,
    normalize_product,
    infer_product,
    classify_topics,
    topic_subtopics,
    classify_subtopics,
    sort_topics,
)
