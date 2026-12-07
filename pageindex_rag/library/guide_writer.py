"""Writing the agents.md guides from the catalog."""

import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List

from ..common import financial_year as fy
from ..models import CatalogEntry
from .topics import SUBTOPIC_KEYWORDS, TOPIC_KEYWORDS, topic_subtopics
from .guide_format import (
    GENERATED_NOTE,
    GUIDE_NAME,
    NO_RULES,
    PRODUCT_TITLES,
    RULES_END,
    RULES_START,
    _CIRCULARS_HEADING,
    product_topics,
    read_rules,
    topic_slug,
)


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
RECENT_PER_TOPIC = 3
# Characters of the summary line of each circular in a topic guide: its subject and
# description (written when its PageIndex tree was built). Large enough to keep the
# whole description: the facts a question names (an MCC code, a date, a limit) are
# often near its end. A guide longer than one prompt is read in parts.
SUMMARY_CHARS = 1100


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
    """Subject and description, for a topic guide."""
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
