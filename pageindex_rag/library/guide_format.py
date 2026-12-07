"""The agents.md guide format and how guides are read."""

import re
from pathlib import Path
from typing import Dict, List, Tuple

from .topics import RUPAY_TOPIC_KEYWORDS, UPI_TOPIC_KEYWORDS


GUIDE_NAME = "agents.md"
RULES_START = "<!-- routing-rules:start -->"
RULES_END = "<!-- routing-rules:end -->"
NO_RULES = "(none yet)"
GENERATED_NOTE = (
    "<!-- Generated from the catalog each time it is saved. Edit only the text between "
    "the routing-rules markers; it is kept. -->"
)
PRODUCT_TITLES = {"upi": "UPI", "rupay": "RuPay"}
PRODUCT_TOPICS = {"upi": UPI_TOPIC_KEYWORDS, "rupay": RUPAY_TOPIC_KEYWORDS}
_CHOICE_HEADING = re.compile(r"^###\s+(\d+)\.\s+\[(.+?)\]\(([^)]+?)/agents\.md\)", re.MULTILINE)
_CIRCULAR_LINE = re.compile(r"^(\d+)\.\s.*\(`([^`]+)`\)\s*$")
_CIRCULARS_HEADING = "## Circulars by financial year"
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def topic_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "topic"


def general_topic(product: str) -> str:
    return f"General {product.upper()}"


def product_topics(product: str) -> List[str]:
    """Topic labels a circular of this product can be placed in, in guide order."""
    return list(PRODUCT_TOPICS.get(product, {})) + [general_topic(product)]


def products_named(question: str) -> List[str]:
    """Products a question names outright: "RuPay", "UPI", or both."""
    text = question or ""
    named = []
    if re.search(r"\bru\s*pay\b", text, re.IGNORECASE):
        named.append("rupay")
    if re.search(r"\bupi\b", text, re.IGNORECASE):
        named.append("upi")
    return named


def read_rules(path: Path) -> str:
    """The hand-written text between the routing-rules markers, or ""."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""
    start, end = text.find(RULES_START), text.find(RULES_END)
    if start < 0 or end < start:
        return ""
    return text[start + len(RULES_START):end].strip()


def read_choices(path: Path) -> List[Tuple[int, str, str]]:
    """(number, title, folder) of each sub-folder a root or product guide lists."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [(int(n), title, folder) for n, title, folder in _CHOICE_HEADING.findall(text)]


def read_circulars(path: Path) -> Dict[int, str]:
    """doc_id of each numbered circular line in a topic guide."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    found = {}
    for line in lines:
        match = _CIRCULAR_LINE.match(line)
        if match:
            found[int(match.group(1))] = match.group(2)
    return found


def _for_prompt(text: str) -> str:
    """Guide text without comments; an empty rules placeholder is left out too."""
    text = _COMMENT.sub("", text).replace(f"\n{NO_RULES}\n", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def guide_for_prompt(path: Path, budget_chars: int) -> str:
    """A root or product guide's text for an LLM prompt, fitted to budget_chars.

    Lines that only give examples ("Recent: ...") go first when it is too long;
    the numbered choices and the rules are kept.
    """
    try:
        text = _for_prompt(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return ""
    if len(text) > budget_chars:
        text = "\n".join(line for line in text.splitlines() if not line.startswith("Recent:"))
    if len(text) > budget_chars:
        text = "\n".join(
            line if not line.startswith("Covers:") else line[:160] for line in text.splitlines()
        )
    return text[:budget_chars]


def topic_guide_parts(path: Path, budget_chars: int) -> List[str]:
    """A topic guide split into prompt-sized parts.

    Each part has the guide's opening text and routing rules, then as many
    circular lines (under their financial-year headings) as fit budget_chars.
    Circular numbers are those of the whole guide, so a choice in any part
    names one circular.
    """
    try:
        text = _for_prompt(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return []
    head, _, body = text.partition(_CIRCULARS_HEADING)
    head = head.strip() + "\n\n" + _CIRCULARS_HEADING + "\n"
    room = max(budget_chars - len(head), 400)
    parts: List[str] = []
    current: List[str] = []
    year = ""
    used = 0
    for line in body.splitlines():
        if not line.strip():
            continue
        if line.startswith("### "):
            year = line
            current.append(line)
            used += len(line) + 1
            continue
        if any(not item.startswith("### ") for item in current) and used + len(line) + 1 > room:
            parts.append(head + "\n".join(current))
            current, used = [year], len(year) + 1
        current.append(line)
        used += len(line) + 1
    if any(not item.startswith("### ") for item in current):
        parts.append(head + "\n".join(current))
    return parts


def read_placements(library_dir: Path) -> Dict[str, Tuple[List[str], List[str]]]:
    """(topics, subtopics) by doc_id, as the guides list them. Only folders a guide
    names are read, so a folder no longer listed places nothing."""
    library_dir = Path(library_dir)
    found: Dict[str, Tuple[List[str], List[str]]] = {}

    def add(guide: Path, topic: str, subtopic: str = "") -> None:
        for doc_id in read_circulars(guide).values():
            topics, subtopics = found.setdefault(doc_id, ([], []))
            if topic not in topics:
                topics.append(topic)
            if subtopic and subtopic not in subtopics:
                subtopics.append(subtopic)

    for _, _, product in read_choices(library_dir / GUIDE_NAME):
        for _, topic, folder in read_choices(library_dir / product / GUIDE_NAME):
            guide = library_dir / product / folder / GUIDE_NAME
            add(guide, topic)
            for _, subtopic, sub_folder in read_choices(guide):
                add(guide.parent / sub_folder / GUIDE_NAME, topic, subtopic)
    return found
