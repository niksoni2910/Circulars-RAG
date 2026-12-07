"""Linking circulars: addenda to what they amend, and yearly series."""

import re
from collections import defaultdict
from pathlib import Path
from typing import List, Dict

from ..common import financial_year as fy
from ..common.circular_ids import circular_keys, first_circular_key, split_key
from ..models import CatalogEntry
from .labels import has_own_number


# A lettered circular (OC 94A) joins the family of its number only if its subject says
# it amends something, names the number, or shares a distinctive word with the family:
# OC 39A of 2025-26 (deemed approval) is not an addendum of OC 39 of 2017-18 (merchant
# onboarding).
_AMENDS_RE = re.compile(r"addend|amend|corrigend|revis|modif|extension|further to|in continuation|reminder",
                        re.IGNORECASE)
_SUBJECT_WORD_RE = re.compile(r"[a-z]{5,}")
_COMMON_SUBJECT_WORDS = {
    "circular", "circulars", "addendum", "implementation", "introduction", "guidelines", "guideline",
    "enhancement", "enhancements", "revision", "revised", "modification", "compliance", "members",
    "member", "banks", "payment", "payments", "transaction", "transactions", "process", "unified",
    "interface", "rupay", "effective", "regarding", "update", "updates", "change", "changes",
    "requirements", "participants", "ecosystem", "merchant", "merchants", "limit", "limits",
}


def own_circular_key(entry: CatalogEntry) -> str:
    """Key of a circular's own number ("94A"), or "" (also for an attachment).

    From the circular number when it is written with "OC" or "Circular"; else from the
    file name ("RuPay_I_OC023A_...pdf" for "NPCURuPay/023A/2023-24"), but only when the
    circular number holds that number: the file name "Compliance to Circular 15B and
    32" names the circulars NPCI/2018-19/IS/001 is about, not its own number.
    """
    if entry.attached_to:
        return ""
    key = first_circular_key(entry.circular_number)
    if key:
        return key
    key = first_circular_key(Path(entry.filename).stem.replace("_", " "))
    if not key:
        return ""
    number, letter = split_key(key)
    if has_own_number(entry.circular_number) and not re.search(
        rf"(?<!\d)0*{number}\s*{letter}(?![0-9A-Za-z])", entry.circular_number, re.IGNORECASE
    ):
        return ""
    return key


def _subject_words(entry: CatalogEntry) -> set:
    return set(_SUBJECT_WORD_RE.findall((entry.subject or "").lower())) - _COMMON_SUBJECT_WORDS


def link_addenda(entries: List[CatalogEntry]) -> Dict[str, List[str]]:
    """linked doc_ids by doc_id, newest financial year first. Two circulars are linked when

    - they share a number and at least one has a letter suffix (OC 94 and OC 94A; OC
      141B and OC 141D, addenda of one circular even when OC 141 itself is not
      indexed), and the lettered one is related to the family (see _AMENDS_RE). Two
      circulars with the same number and no suffix are not linked: OC 97 is both an
      IMPS-and-UPI circular and a UPI one.
    - one names the other's number in its subject ("Extension to UPI circular OC No.
      60") and exactly one circular has that number.

    UPI numbers run on across years; RuPay numbers restart each financial year, so
    RuPay circulars are matched within their year.
    """
    own = [(own_circular_key(e), e) for e in entries if not e.attached_to]
    keyed = [(key, e) for key, e in own if key]

    def scope(entry: CatalogEntry) -> tuple:
        return (entry.product, entry.financial_year if entry.product == "rupay" else "")

    families: Dict[tuple, List[tuple]] = defaultdict(list)
    by_key: Dict[tuple, List[CatalogEntry]] = defaultdict(list)
    for key, entry in keyed:
        families[scope(entry) + (split_key(key)[0],)].append((key, entry))
        by_key[(entry.product, key)].append(entry)

    linked: Dict[str, set] = defaultdict(set)

    def link(a: CatalogEntry, b: CatalogEntry) -> None:
        if a.doc_id != b.doc_id:
            linked[a.doc_id].add(b.doc_id)
            linked[b.doc_id].add(a.doc_id)

    for members in families.values():
        for key, entry in members:
            number, letter = split_key(key)
            if not letter:
                continue
            others = [(k, e) for k, e in members if k != key]
            words = _subject_words(entry)
            related = (
                _AMENDS_RE.search(entry.subject or "")
                or number in {split_key(k)[0] for k in circular_keys(entry.subject)}
                or any(words & _subject_words(e) for _, e in others)
            )
            if related:
                for _, other in others:
                    link(entry, other)

    for key, entry in own:
        for ref in circular_keys(entry.subject) - {key}:
            found = [e for e in by_key.get((entry.product, ref), []) if e.doc_id != entry.doc_id]
            if entry.product == "rupay":
                found = [e for e in found if e.financial_year == entry.financial_year]
            if len(found) == 1:
                link(entry, found[0])

    by_id = {e.doc_id: e for e in entries}
    return {
        doc_id: sorted(ids, key=lambda d: (fy.sort_key(by_id[d].financial_year), by_id[d].filename.lower()),
                       reverse=True)
        for doc_id, ids in linked.items()
    }


# Yearly reissues (see link_series). Words that do not tell one document from another,
# and card variants: "Platinum and Select" (2025-26) is what "Premium" was before.
_SERIES_MIN_SIMILARITY = 0.6
_SERIES_STOP_WORDS = {
    "for", "the", "and", "of", "regarding", "revised", "rupay", "npci", "pdf", "cards", "card",
    "with", "from", "under", "this", "document", "annexure", "fy",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
}
# An addendum changes a circular; it does not reissue it (see link_addenda).
_ADDENDUM_RE = re.compile(r"addend|corrigend|amendment", re.IGNORECASE)
_SERIES_VARIANTS = {"platinum": "premium", "select": "premium", "premium": "premium", "higher": "premium",
                    "variant": "premium", "pmjdy": "pmjdy", "nonpremium": "nonpremium"}
_DOWNLOAD_SUFFIX = re.compile(r"(?:_[0-9a-f]{8})?$")


def series_title_words(entry: CatalogEntry) -> set:
    """Words of an entry's subject and file name with years, numbers and download ids
    removed, card variants named one way, and "annexure b" as one word."""
    name = _DOWNLOAD_SUFFIX.sub("", Path(entry.filename).stem)
    text = f"{entry.subject} {name}".lower().replace("annerxure", "annexure").replace("_", " ")
    text = re.sub(r"non[\s-]*premium", "nonpremium", text)
    text = re.sub(r"(?:19|20)?\d{2}\s*[-–/]\s*\d{2,4}", " ", text)
    words = {f"annex{letter}" for letter in re.findall(r"annexure\s*[-–:]?\s*([a-z])\b", text)}
    for word in re.findall(r"[a-z]{3,}", text):
        if word not in _SERIES_STOP_WORDS:
            words.add(_SERIES_VARIANTS.get(word, word))
    return words


def link_series(entries: List[CatalogEntry]) -> Dict[str, List[str]]:
    """Other years of the same document, newest first, by doc_id.

    NPCI reissues some documents every financial year with nearly the same text: the
    RuPay insurance program circulars and their Annexures A to D (claims process, FAQs,
    claim form, declaration form), one set for each card variant, and the yearly
    self-attestation circulars. Two entries are one series when

    - both name a financial year in their subject or file name ("Claim Form 2023-24",
      "Self-Attestation ... for F.Y. 2025-26"), which a yearly document does; circulars
      with similar subjects and no year in them are usually different rules;
    - they are of one product and different financial years, and neither is an addendum;
    - their title words (see series_title_words) mostly agree (Jaccard similarity at
      least 0.6), and they name the same annexure letter and card variant.
    """
    def names_year(entry: CatalogEntry) -> bool:
        return bool(fy.from_range_text(f"{entry.subject} {Path(entry.filename).stem.replace('_', '-')}"))

    dated = [
        e for e in entries
        if e.financial_year and e.financial_year != fy.UNDATED and names_year(e)
        and not _ADDENDUM_RE.search(f"{e.subject} {e.filename}")
    ]
    words = {e.doc_id: series_title_words(e) for e in dated}

    def marks(doc_id: str) -> set:
        return {w for w in words[doc_id]
                if w.startswith("annex") or w == "closure" or w in _SERIES_VARIANTS.values()}

    parent = {e.doc_id: e.doc_id for e in dated}

    def root(doc_id: str) -> str:
        while parent[doc_id] != doc_id:
            parent[doc_id] = parent[parent[doc_id]]
            doc_id = parent[doc_id]
        return doc_id

    for i, a in enumerate(dated):
        for b in dated[i + 1:]:
            if a.product != b.product or a.financial_year == b.financial_year:
                continue
            wa, wb = words[a.doc_id], words[b.doc_id]
            if not wa or not wb or marks(a.doc_id) != marks(b.doc_id):
                continue
            if len(wa & wb) / len(wa | wb) >= _SERIES_MIN_SIMILARITY:
                parent[root(a.doc_id)] = root(b.doc_id)

    groups: Dict[str, List[CatalogEntry]] = defaultdict(list)
    for entry in dated:
        groups[root(entry.doc_id)].append(entry)
    series: Dict[str, List[str]] = {}
    for members in groups.values():
        if len({m.financial_year for m in members}) < 2:
            continue
        ordered = sorted(members, key=lambda e: (fy.sort_key(e.financial_year), e.filename.lower()), reverse=True)
        for entry in ordered:
            series[entry.doc_id] = [m.doc_id for m in ordered if m.doc_id != entry.doc_id]
    return series
