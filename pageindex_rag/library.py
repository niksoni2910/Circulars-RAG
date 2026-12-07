"""Topic-first library of agents.md routing guides: the retrieval index.

    library/
      agents.md                     which product folder to go into
      upi/agents.md                 which topic folder to go into
      upi/<topic>/agents.md         the topic's circulars by financial year, numbered,
                                    each with a one-line summary
      upi/<topic>/<subtopic>/agents.md
                                    for a topic split into subtopics (topics.SUBTOPIC_KEYWORDS):
                                    the topic's guide lists its subtopics, and each
                                    subtopic's guide lists its circulars

Each circular's PageIndex tree (trees/<doc_id>_tree.json) is the next level down:
its sections and page ranges, then the pages themselves.

Every guide is regenerated from the catalog whenever the catalog is saved, except
the text between the routing-rules markers. That part is written by hand and kept,
so rules such as "RuPay AutoPay questions go to ..." survive re-indexing.

The guides are read at both ends, by the LLM:
- indexing: a new circular is placed in topics by reading its product guide
  (LibraryNavigator.place);
- questions: a question goes down the root and product guides to one or two
  topic folders (LibraryNavigator.route), and the LLM then picks circulars from
  those topic guides (LibraryNavigator.choose_circulars).
"""

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import financial_year as fy
from .config import LARGE_CONTEXT_TOKENS, PipelineConfig
from .models import CatalogEntry
from .topics import RUPAY_TOPIC_KEYWORDS, SUBTOPIC_KEYWORDS, TOPIC_KEYWORDS, UPI_TOPIC_KEYWORDS, topic_subtopics

logger = logging.getLogger(__name__)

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

# Rules written into a guide that has none ("(none yet)"); edit them in the guide.
# They steer both where a new circular is placed and where a question is sent.
DEFAULT_ROOT_RULES = """- A question or circular that names RuPay, or is about cards (debit, credit, prepaid), card insurance, POS terminals, card fees or RuPay AutoPay on cards, goes to RuPay.
- A question or circular that names UPI, or is about VPAs, UPI PIN, UPI AutoPay mandates, QR, UPI Lite or UPI 123Pay, goes to UPI.
- URCS (UPI's dispute, adjustment and settlement back office) is UPI. NFS, RGCS and iRGCS (card and ATM back offices) are RuPay.
- "RuPay on UPI" (RuPay credit cards on UPI) belongs to both; choose both.
- If a question could be about either product, choose both."""

DEFAULT_PRODUCT_RULES = {
    "upi": """- Choose "General UPI" only when no other topic fits.
- Restrictions on UPI collect requests (P2P collect, or collect for some merchant categories (MCCs), platforms or users) are in "Limits & transaction categories" and "Authentication & security".
- URCS user IDs, passwords and access are in "Authentication & security"; URCS disputes and adjustments are in "Reconciliation & disputes"; URCS settlement and GST reports are in "Settlement & clearing".
- Scheduled maintenance, downtime and the SMS alerts customers get about them are in "Routing & availability".""",
    "rupay": """- Choose "General RUPAY" only when no other topic fits.
- RuPay AutoPay, e-mandates and recurring transactions on cards (AFA limits, pre-debit notifications) are in "RuPay security & fraud prevention" and "RuPay compliance & member requirements".
- Incentives NPCI pays to banks (volume based incentive, and the On-Us data banks submit to compute it) are in "RuPay fees, interchange & surcharges".
- Inquiries, retrieval requests, chargebacks and their timelines are in "RuPay disputes, chargebacks & arbitration", also for transactions on partner networks such as UnionPay International, Discover or JCB. "RuPay international & cross-border" is for enabling and settling international use of RuPay cards.""",
}

# At most this many folders are chosen at each step.
MAX_PRODUCTS = 2
MAX_TOPICS = 2
MAX_SUBTOPICS = 2
NAVIGATION_REPLY_TOKENS = 150
RECENT_PER_TOPIC = 3
# Characters of the summary line of each circular in a topic guide: its subject and
# description (written when its PageIndex tree was built). 420 keeps the whole
# description for about 90% of circulars; the facts a question names (an MCC code, a
# date, a limit) are often near its end. A guide longer than one prompt is read in parts.
SUMMARY_CHARS = 420


def _choice_limit(config: PipelineConfig, default: int) -> int:
    return default + 1 if config.llm.context_tokens >= LARGE_CONTEXT_TOKENS else default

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


# ---------------------------------------------------------------- reading guides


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


# ---------------------------------------------------------------- writing guides


def _rules_section(path: Path, default: str = NO_RULES) -> str:
    existing = read_rules(path) if path.exists() else ""
    body = existing if existing and existing != NO_RULES else default
    return (
        "## Routing rules\n\n"
        "<!-- Hand-written: kept when this file is regenerated. One rule per line. -->\n"
        f"{RULES_START}\n{body}\n{RULES_END}\n"
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    partial = path.with_suffix(".md.part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"


def one_line_summary(entry: CatalogEntry) -> str:
    """Subject and the start of the description, for a topic guide."""
    subject = re.sub(r"\s+", " ", entry.subject or entry.filename).strip()
    description = re.sub(r"\s+", " ", entry.doc_description or "").strip()
    text = f"{subject}. {description}" if description and description.lower() != subject.lower() else subject
    return _clip(text, SUMMARY_CHARS)


def _year_span(entries: Iterable[CatalogEntry]) -> str:
    years = sorted({e.financial_year for e in entries if e.financial_year and e.financial_year != fy.UNDATED},
                   key=fy.sort_key)
    if not years:
        return "no financial year found"
    return years[0] if len(years) == 1 else f"{years[0]} to {years[-1]}"


def _newest_first(entries: Iterable[CatalogEntry]) -> List[CatalogEntry]:
    return sorted(entries, key=lambda e: (fy.sort_key(e.financial_year), e.filename.lower()), reverse=True)


def write_library(
    library_dir: Path,
    entries: List[CatalogEntry],
    label: Callable[[CatalogEntry], str],
) -> None:
    """Write the root, product and topic guides for these entries.

    label(entry) is the name a circular is listed by. Hand-written rules in
    existing guides are kept; folders of topics that no longer have circulars are
    left on disk (with their rules) but no longer listed.
    """
    library_dir = Path(library_dir)
    by_product: Dict[str, List[CatalogEntry]] = defaultdict(list)
    for entry in entries:
        by_product[entry.product or "upi"].append(entry)
    products = [p for p in PRODUCT_TITLES if p in by_product] + sorted(
        p for p in by_product if p not in PRODUCT_TITLES
    )

    root = library_dir / GUIDE_NAME
    lines = [
        "# NPCI circulars library",
        GENERATED_NOTE,
        "",
        f"{len(entries)} circulars, organised by product, then topic, then financial year. "
        "Choose the product folder(s) that hold the circular for the question.",
        "",
        _rules_section(root, DEFAULT_ROOT_RULES),
        "## Products",
        "",
    ]
    for number, product in enumerate(products, start=1):
        docs = by_product[product]
        topic_counts: Dict[str, int] = defaultdict(int)
        for entry in docs:
            for topic in entry.topics:
                topic_counts[topic] += 1
        biggest = sorted(topic_counts, key=lambda t: -topic_counts[t])
        lines += [
            f"### {number}. [{PRODUCT_TITLES.get(product, product.upper())}]({product}/{GUIDE_NAME})",
            f"{len(docs)} circulars in {len(topic_counts)} topics, {_year_span(docs)}.",
            f"Topics: {'; '.join(biggest)}.",
            "",
        ]
        _write_product(library_dir / product, product, docs, label)
    _write(root, "\n".join(lines).rstrip() + "\n")


def _write_product(folder: Path, product: str, docs: List[CatalogEntry], label) -> None:
    by_topic: Dict[str, List[CatalogEntry]] = defaultdict(list)
    for entry in docs:
        for topic in entry.topics:
            by_topic[topic].append(entry)
    order = {topic: n for n, topic in enumerate(product_topics(product))}
    topics = sorted(by_topic, key=lambda t: (order.get(t, len(order)), t.lower()))
    title = PRODUCT_TITLES.get(product, product.upper())

    guide = folder / GUIDE_NAME
    lines = [
        f"# {title} circulars",
        GENERATED_NOTE,
        "",
        f"{len(docs)} {title} circulars in {len(topics)} topics. A circular can be in more than one "
        f"topic. Choose the topic folder(s) that hold the circular for the question.",
        "",
        _rules_section(guide, DEFAULT_PRODUCT_RULES.get(product, NO_RULES)),
        "## Topics",
        "",
    ]
    for number, topic in enumerate(topics, start=1):
        topic_docs = by_topic[topic]
        terms = TOPIC_KEYWORDS.get(topic, ())
        covers = ", ".join(terms) if terms else "circulars that match no other topic"
        lines += _choice_lines(number, topic, topic_slug(topic), topic_docs, covers, label)
        if topic_subtopics(topic):
            _write_split_topic(folder / topic_slug(topic), title, topic, topic_docs, label)
        else:
            _write_topic(folder / topic_slug(topic), f"{title} > {topic}", topic_docs, label, terms)
    _write(guide, "\n".join(lines).rstrip() + "\n")


def _choice_lines(number: int, name: str, slug: str, docs: List[CatalogEntry], covers: str, label) -> List[str]:
    """A numbered sub-folder in a product guide or a split topic's guide."""
    recent = "; ".join(
        f"{label(e) or e.filename} {_clip(e.subject or e.filename, 70)}"
        for e in _newest_first(docs)[:RECENT_PER_TOPIC]
    )
    return [
        f"### {number}. [{name}]({slug}/{GUIDE_NAME})",
        f"{len(docs)} circulars, {_year_span(docs)}.",
        f"Covers: {covers}.",
        f"Recent: {recent}.",
        "",
    ]


def _write_split_topic(folder: Path, product_title: str, topic: str, docs: List[CatalogEntry], label) -> None:
    """A topic too long for one prompt: its guide lists subtopic folders
    (topics.SUBTOPIC_KEYWORDS), and each subtopic's guide lists its circulars."""
    guide = folder / GUIDE_NAME
    terms = TOPIC_KEYWORDS.get(topic, ())
    lines = [
        f"# {product_title} > {topic}",
        GENERATED_NOTE,
        "",
        f"{len(docs)} circulars in subtopics, {_year_span(docs)}. "
        + (f"Covers: {', '.join(terms)}. " if terms else "")
        + "A circular can be in more than one subtopic. Choose the subtopic folder(s) that hold "
        "the circular for the question.",
        "",
        _rules_section(guide),
        "## Subtopics",
        "",
    ]
    number = 0
    for subtopic, keywords in SUBTOPIC_KEYWORDS[topic].items():
        sub_docs = [e for e in docs if subtopic in e.subtopics]
        if not sub_docs:
            continue
        number += 1
        covers = ", ".join(keywords) if keywords else "circulars of this topic that match no other subtopic"
        lines += _choice_lines(number, subtopic, topic_slug(subtopic), sub_docs, covers, label)
        _write_topic(folder / topic_slug(subtopic), f"{product_title} > {topic} > {subtopic}", sub_docs, label,
                     keywords)
    _write(guide, "\n".join(lines).rstrip() + "\n")


def _write_topic(folder: Path, heading: str, docs: List[CatalogEntry], label, terms) -> None:
    guide = folder / GUIDE_NAME
    lines = [
        f"# {heading}",
        GENERATED_NOTE,
        "",
        f"{len(docs)} circulars, {_year_span(docs)}. "
        + (f"Covers: {', '.join(terms)}." if terms else "Circulars that match no other topic."),
        "Choose the numbered circulars most likely to hold the answer; each is then "
        "read through its PageIndex tree.",
        "",
        _rules_section(guide),
        _CIRCULARS_HEADING,
        "",
    ]
    by_year: Dict[str, List[CatalogEntry]] = defaultdict(list)
    for entry in docs:
        by_year[entry.financial_year or fy.UNDATED].append(entry)
    number = 0
    for year in sorted(by_year, key=fy.sort_key, reverse=True):
        lines += [f"### {fy.title(year)}", ""]
        for entry in sorted(by_year[year], key=lambda e: e.filename.lower()):
            number += 1
            lines.append(
                f"{number}. {label(entry) or entry.filename} | {entry.date or 'no date'} | "
                f"{one_line_summary(entry)} (`{entry.doc_id}`)"
            )
        lines.append("")
    _write(guide, "\n".join(lines).rstrip() + "\n")


# ---------------------------------------------------------------- navigating


NAVIGATION_PROMPT = """You navigate a library of NPCI UPI and RuPay circulars one folder at a time.
Below is the current folder's guide (agents.md): its routing rules and its numbered sub-folders.
{task}
Follow the routing rules. Choose at most {max_choices}; choose more than one only when each could hold it.

Return ONLY valid JSON, for example:
{{"choices": [1], "reason": "Brief reason"}}"""

CIRCULAR_PROMPT = """You choose which NPCI UPI and RuPay circulars to read to answer a user question.
Below is (part of) a topic folder's guide (agents.md): its routing rules, then its circulars by
financial year, numbered, each with its circular number, date and a one-line summary.
Choose the circulars most likely to contain the answer, best first. When an addendum updates an
earlier circular and either is relevant, choose both. When the question names a financial year
(FY, April to March), prefer circulars of that year. Follow the routing rules.
Choose at most {max_choices}. Choose none if no circular fits.

Return ONLY valid JSON, for example:
{{"choices": [12, 3], "reason": "Brief reason"}}"""

INDEX_TERMS_PROMPT = """You look up a user question in the back-of-book index of NPCI UPI and RuPay circulars.
The index lists the words of every circular's section titles and section summaries.
Give 2 to 5 terms to look up: the specific things the question asks about, written as a circular
would name them (for example "account number masking", "lounge access", "chargeback TAT"). When
the question words a thing informally, add the term a circular would use for it. Leave out words
that fit any circular, such as UPI, RuPay, NPCI, circular, bank or transaction.

Return ONLY valid JSON, for example:
{"terms": ["account number masking", "display of account number"]}"""
MAX_INDEX_TERMS = 5

_QUESTION_TASK = "Choose the sub-folder(s) most likely to hold the circular that answers the user question."
_PLACE_TASK = "Choose the sub-folder(s) this new circular belongs in."


@dataclass
class Route:
    """Where a question was sent: products, (product, topic, folder) and each step taken."""

    products: List[str] = field(default_factory=list)
    topics: List[Tuple[str, str, str]] = field(default_factory=list)
    steps: List[Dict[str, object]] = field(default_factory=list)


class LibraryNavigator:
    """Reads the agents.md guides with the LLM to choose folders and circulars."""

    def __init__(self, config, llm_client, library_dir: Path):
        self.config = config
        self.llm = llm_client
        self.library_dir = Path(library_dir)

    @property
    def root_guide(self) -> Path:
        return self.library_dir / GUIDE_NAME

    def available(self) -> bool:
        return self.root_guide.exists()

    def topic_guide(self, product: str, folder: str) -> Path:
        return self.library_dir / product / folder / GUIDE_NAME

    def _ask(self, system: str, user: str):
        try:
            return self.llm.chat_json(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                model=self.config.llm.effective_query_model,
                max_tokens=NAVIGATION_REPLY_TOKENS,
            )
        except Exception as exc:
            logger.warning("Navigation call failed (%s)", exc)
            return None

    def _budget(self, *texts: str) -> int:
        from .retriever import char_budget  # retriever imports this module

        return char_budget(self.config.llm.context_tokens, *texts, reply_tokens=NAVIGATION_REPLY_TOKENS)

    def choose(self, guide: Path, subject: str, task: str, max_choices: int) -> Tuple[List[Tuple[str, str]], str]:
        """(title, folder) of the sub-folders the LLM chose from a guide, and its reason."""
        choices = read_choices(guide)
        if not choices:
            return [], "guide lists no sub-folders"
        if len(choices) == 1:
            return [(choices[0][1], choices[0][2])], "only one sub-folder"
        system = NAVIGATION_PROMPT.format(task=task, max_choices=max_choices)
        budget = self._budget(system, subject)
        user = f"{subject}\n\nGuide ({guide.relative_to(self.library_dir).as_posix()}):\n" + guide_for_prompt(
            guide, max(budget - 40, 500)
        )
        result = self._ask(system, user)
        if result is None:
            return [], "LLM call failed"
        by_number = {n: (title, folder) for n, title, folder in choices}
        names = {}
        for n, title, folder in choices:
            names[title.lower()] = n
            names[folder.lower()] = n
        picked = [by_number[n] for n in parse_numbers(result, set(by_number), max_choices, names)]
        return picked, _reason(result)

    def route(self, question: str) -> Route:
        """Send a question down the root and product guides to at most MAX_TOPICS
        topic folders per product."""
        route = Route()
        if not self.available():
            return route
        subject = f"User question: {question}"
        known = {folder for _, _, folder in read_choices(self.root_guide)}
        named = [p for p in products_named(question) if p in known]
        if named:
            route.products = named
            route.steps.append({"guide": GUIDE_NAME, "chosen": named, "reason": "product named in the question"})
        else:
            picked, reason = self.choose(self.root_guide, subject, _QUESTION_TASK, MAX_PRODUCTS)
            route.products = [folder for _, folder in picked]
            route.steps.append({"guide": GUIDE_NAME, "chosen": route.products, "reason": reason})

        for product in route.products:
            guide = self.library_dir / product / GUIDE_NAME
            picked, reason = self.choose(guide, subject, _QUESTION_TASK, _choice_limit(self.config, MAX_TOPICS))
            route.steps.append({"guide": f"{product}/{GUIDE_NAME}", "chosen": [t for t, _ in picked],
                                "reason": reason})
            for topic, folder in picked:
                topic_guide = self.topic_guide(product, folder)
                if not read_choices(topic_guide):
                    route.topics.append((product, topic, folder))
                    continue
                # A split topic: one more level, its subtopics.
                subs, reason = self.choose(
                    topic_guide, subject, _QUESTION_TASK, _choice_limit(self.config, MAX_SUBTOPICS)
                )
                route.steps.append({"guide": f"{product}/{folder}/{GUIDE_NAME}", "chosen": [s for s, _ in subs],
                                    "reason": reason})
                route.topics += [(product, f"{topic} > {sub}", f"{folder}/{sub_folder}") for sub, sub_folder in subs]
        return route

    def choose_circulars(
        self,
        question: str,
        route: Route,
        max_docs: int,
        index_listing: Optional[Callable[[List[str], int], str]] = None,
    ) -> Tuple[List[str], List[Dict[str, object]]]:
        """doc_ids the LLM chose from the topic guides of a route, best first, and the steps.

        A long topic guide is read in parts. index_listing(chosen, budget_chars) gives
        numbered circular lines from the term index (term_index.py), in the topic
        guides' line format, for circulars not chosen yet; they are read as one more
        part. When
        more than max_docs are chosen overall, one more call picks max_docs from the
        chosen circulars' lines.
        """
        subject = f"User question: {question}"
        system = CIRCULAR_PROMPT.format(max_choices=max_docs)
        budget = self._budget(system, subject)
        chosen: List[str] = []
        line_of: Dict[str, str] = {}
        steps: List[Dict[str, object]] = []

        def read_part(name: str, part: str) -> None:
            in_part = {}
            for line in part.splitlines():
                match = _CIRCULAR_LINE.match(line)
                if match:
                    in_part[int(match.group(1))] = match.group(2)
                    line_of.setdefault(match.group(2), line.split(". ", 1)[-1])
            if not in_part:
                return
            result = self._ask(system, f"{subject}\n\n{name}:\n{part}")
            picked = [in_part[n] for n in parse_numbers(result, set(in_part), max_docs)] if result else []
            steps.append({"guide": name, "chosen": picked, "reason": _reason(result) if result else "LLM call failed"})
            chosen.extend(doc_id for doc_id in picked if doc_id not in chosen)

        for product, topic, folder in route.topics:
            guide = self.topic_guide(product, folder)
            for part in topic_guide_parts(guide, max(budget - 60, 800)):
                read_part(f"Guide ({product}/{folder}/{GUIDE_NAME})", part)
        if index_listing:
            listing = index_listing(list(chosen), max(budget - 120, 800))
            if listing:
                read_part("Index of section titles (circulars not chosen from the topic guides)", listing)

        if len(chosen) > max_docs:
            listing = "\n".join(f"{n}. {line_of.get(doc_id, doc_id)}" for n, doc_id in enumerate(chosen, 1))
            result = self._ask(system, f"{subject}\n\nCirculars chosen from the topic guides:\n{listing}")
            numbers = parse_numbers(result, set(range(1, len(chosen) + 1)), max_docs) if result else []
            final = [chosen[n - 1] for n in numbers] or chosen[:max_docs]
            steps.append({"guide": "final choice", "chosen": final,
                          "reason": _reason(result) if result else "LLM call failed; kept the first"})
            chosen = final
        return chosen, steps

    def index_terms(self, question: str) -> List[str]:
        """Terms to look up in the term index for a question, chosen by the LLM."""
        result = self._ask(INDEX_TERMS_PROMPT, f"User question: {question}")
        raw = result.get("terms") if isinstance(result, dict) else result
        if not isinstance(raw, list):
            return []
        terms = []
        for item in raw:
            term = re.sub(r"\s+", " ", str(item)).strip()
            if term and term.lower() not in {t.lower() for t in terms}:
                terms.append(term)
        return terms[:MAX_INDEX_TERMS]

    def place(self, product: str, circular_number: str, subject: str, description: str) -> List[str]:
        """Topics a new circular belongs in, chosen from its product's guide; [] when
        the guide is missing or the LLM gives no valid topic (keywords decide then)."""
        guide = self.library_dir / product / GUIDE_NAME
        if not guide.exists():
            return []
        text = (
            "New circular:\n"
            f"circular: {circular_number or 'N/A'}\n"
            f"subject: {_clip(subject, 300)}\n"
            f"summary: {_clip(description, 700)}"
        )
        allowed = set(product_topics(product))
        picked, _ = self.choose(guide, text, _PLACE_TASK, _choice_limit(self.config, MAX_TOPICS))
        return [topic for topic, _ in picked if topic in allowed]

    def place_subtopics(
        self, product: str, topics: Iterable[str], circular_number: str, subject: str, description: str
    ) -> List[str]:
        """Subtopics of a circular in each of its topics that is split, chosen from the
        topic's guide; [] when none is chosen (keywords decide then)."""
        text = (
            "New circular:\n"
            f"circular: {circular_number or 'N/A'}\n"
            f"subject: {_clip(subject, 300)}\n"
            f"summary: {_clip(description, 700)}"
        )
        found: List[str] = []
        for topic in topics:
            allowed = topic_subtopics(topic)
            guide = self.topic_guide(product, topic_slug(topic))
            if not allowed or not guide.exists():
                continue
            picked, _ = self.choose(guide, text, _PLACE_TASK, _choice_limit(self.config, MAX_SUBTOPICS))
            found += [sub for sub, _ in picked if sub in allowed and sub not in found]
        return found


def _reason(result) -> str:
    return str(result.get("reason", "")) if isinstance(result, dict) else ""


def parse_numbers(
    result, valid: Iterable[int], max_choices: int, names: Optional[Dict[str, int]] = None
) -> List[int]:
    """Valid choice numbers from a reply such as {"choices": [2, "3"]}, in order.

    A number may be written as 2, "2" or "[2]", or inside {"number": 2}; with
    names, a title or folder name also counts. Anything else is ignored.
    """
    valid = set(valid)
    raw = result.get("choices") if isinstance(result, dict) else result
    if not isinstance(raw, list):
        raw = [raw] if raw is not None else []
    picked: List[int] = []
    for item in raw:
        if isinstance(item, dict):
            item = item.get("number", item.get("choice", item.get("title", "")))
        text = str(item).strip().strip("[]") if item is not None else ""
        number: Optional[int] = None
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            number = int(item)
        elif text.isdigit():
            number = int(text)
        elif names and text.lower() in names:
            number = names[text.lower()]
        if number in valid and number not in picked:
            picked.append(number)
        if len(picked) >= max_choices:
            break
    return picked
