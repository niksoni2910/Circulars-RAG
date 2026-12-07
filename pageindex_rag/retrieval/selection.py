"""Adjusting the chosen circulars: copies, series years, addenda."""

import re
from typing import Any, Dict, List, Tuple

from ..common import financial_year as fy
from ..catalog.labels import has_own_number


# A chosen circular brings at most this many linked circulars (newest first), and
# links add at most this many circulars beyond MAX_DOCS_TO_RETRIEVE in all.
MAX_LINKED_PER_DOC = 2
MAX_LINKED_EXTRA = 2
MAX_RULE_LINKED_EXTRA = 4
LARGE_MAX_LINKED_PER_DOC = 6
LARGE_MAX_LINKED_EXTRA = 6
# Other years of a yearly document added to a comparison question.
MAX_COMPARISON_YEARS = 3
_COMPARISON_RE = re.compile(
    r"\b(?:compar\w*|differences?|differ(?:s|ed)?|chang(?:e|ed|es) (?:since|from|over|between)|"
    r"(?:how|what) (?:has|have|did) .{0,80}?chang\w*|over (?:time|the years)|year[- ]on[- ]year|"
    r"history of|timeline of|evol\w+|versus|vs\.?)(?!\w)",
    re.IGNORECASE,
)


def is_comparison(query: str) -> bool:
    """True for a question about how something differs or changed across circulars."""
    return bool(_COMPARISON_RE.search(query or ""))


def drop_copies(doc_ids: List[str], entries_by_id: Dict[str, Any]) -> List[str]:
    """doc_ids without second copies of one circular: the same product, number and
    subject, indexed twice from two downloads (OC 234 of 2026-27 is listed twice on
    the NPCI website). A copy would take a slot and a share of the answer step's pages."""
    seen = set()
    result = []
    for doc_id in doc_ids:
        entry = entries_by_id.get(doc_id)
        key = None
        if entry and has_own_number(entry.circular_number):
            key = (entry.product, re.sub(r"\W+", "", entry.circular_number.lower()),
                   re.sub(r"\W+", "", (entry.subject or "").lower()))
        if key in seen:
            continue
        if key:
            seen.add(key)
        result.append(doc_id)
    return result


def pick_series_year(
    doc_ids: List[str], entries_by_id: Dict[str, Any], years: set
) -> Tuple[List[str], Dict[str, str]]:
    """doc_ids with each yearly document replaced by the year the question names, and
    which chosen document each replaces.

    Two chosen years of one document become one, so the slot of the other is free.
    When the question names no year, the choice is left as it is: the years of a
    document hold nearly the same text, and the one chosen may be the one whose
    PageIndex tree names the section asked about (an evaluation run that read the
    newest year instead lost a benefit-table answer the older FAQ gave).
    """
    if not years:
        return list(doc_ids), {}
    result: List[str] = []
    replaced: Dict[str, str] = {}
    for doc_id in doc_ids:
        entry = entries_by_id.get(doc_id)
        target = doc_id
        if entry and entry.series_doc_ids:
            members = [doc_id] + [d for d in entry.series_doc_ids if d in entries_by_id]
            in_year = [d for d in members if entries_by_id[d].financial_year in years]
            target = doc_id if doc_id in in_year else (in_year[0] if in_year else doc_id)
        if target in result:
            continue
        result.append(target)
        if target != doc_id and target not in doc_ids:
            replaced[target] = doc_id
    return result, replaced


def add_series_years(
    doc_ids: List[str], entries_by_id: Dict[str, Any], per_doc: int
) -> Tuple[List[str], Dict[str, str]]:
    """doc_ids with up to per_doc other years of each yearly document after it, and
    which chosen document brought each."""
    result: List[str] = []
    added: Dict[str, str] = {}
    for doc_id in doc_ids:
        if doc_id not in result:
            result.append(doc_id)
        entry = entries_by_id.get(doc_id)
        others = [d for d in (entry.series_doc_ids if entry else [])
                  if d in entries_by_id and d not in doc_ids and d not in result]
        for other in others[:per_doc]:
            result.append(other)
            added[other] = doc_id
    return result, added


def oldest_first_within_chains(
    pages: List[Dict[str, Any]], entries_by_id: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """The chosen pages with each chain (a circular, its addenda and other years)
    together and in financial-year then number order, so changes read forwards.
    Chains stay in the order they were first chosen; no page is added or dropped."""
    chain_of: Dict[str, int] = {}
    for number, doc_id in enumerate(dict.fromkeys(p["doc_id"] for p in pages)):
        if doc_id in chain_of:
            continue
        todo = [doc_id]
        while todo:
            current = todo.pop()
            if current in chain_of:
                continue
            chain_of[current] = number
            entry = entries_by_id.get(current)
            if entry:
                todo += list(entry.linked_doc_ids) + list(entry.series_doc_ids)

    def key(page: Dict[str, Any]):
        entry = entries_by_id.get(page["doc_id"])
        year = entry.financial_year if entry else ""
        number = (entry.circular_number if entry else "") or ""
        # "OC 94" sorts before its addendum "OC 94A".
        match = re.search(r"(\d+)\s*([A-Z])?(?![\w])", number.split("/20")[0])
        order = (int(match.group(1)), match.group(2) or "") if match else (0, "")
        return (chain_of[page["doc_id"]], fy.sort_key(year) if year else fy.sort_key(fy.UNDATED),
                order, page["doc_id"], page["page_number"])

    return sorted(pages, key=key)


def add_linked(
    doc_ids: List[str], entries_by_id: Dict[str, Any], per_doc: int, limit: int
) -> Tuple[List[str], Dict[str, str]]:
    """doc_ids with each one's linked circulars placed right after it, and which
    chosen circular brought each added one.

    Each circular brings at most per_doc linked ones (they are stored newest first).
    One already chosen further down moves up next to it. When the list grows past
    limit, added circulars are dropped from the end; the chosen ones are kept.
    """
    result: List[str] = []
    linked_from: Dict[str, str] = {}
    for doc_id in doc_ids:
        if doc_id not in result:
            result.append(doc_id)
        entry = entries_by_id.get(doc_id)
        brought = 0
        for linked in (entry.linked_doc_ids if entry else []):
            if brought == per_doc:
                break
            if linked in result or linked not in entries_by_id:
                continue
            result.append(linked)
            if linked not in doc_ids:
                linked_from[linked] = doc_id
            brought += 1
    while len(result) > limit:
        drop = next((d for d in reversed(result) if d in linked_from), result[-1])
        result.remove(drop)
        linked_from.pop(drop, None)
    return result, linked_from
