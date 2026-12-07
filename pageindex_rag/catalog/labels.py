"""A catalog entry's circular numbers and the labels it is cited by."""

import re
from pathlib import Path
from typing import List, Optional

from ..ingestion.archives import name_inside
from ..common.circular_ids import circular_keys
from ..models import CatalogEntry


# A circular in a zip is the zip's own circular when at least this share of the
# words and numbers of its circular number appear in the download name.
ARCHIVE_NUMBER_MATCH = 0.75


def has_own_number(circular_number: str) -> bool:
    """False for "", "N/A", "Not Specified" and other values without a digit."""
    return bool(re.search(r"\d", circular_number or ""))


def entry_circular_keys(entry: CatalogEntry) -> set:
    """Circular-number keys of an entry: its own number, its file name, and the
    circular it is attached to (see circular_ids.py)."""
    return (
        circular_keys(entry.circular_number)
        | circular_keys(entry.filename)
        | circular_keys(entry.attached_to)
    )


def citation_label(entry: CatalogEntry) -> str:
    """How a document is named in answers and citations.

    A PDF attached to a circular is named with both, e.g. "Annexure C - Claim
    form 2019-20 (attached to NPCI/2019-20/RuPay/003)", so its page numbers are
    not read as pages of the circular itself.
    """
    if entry.attached_to:
        return f"{name_inside(entry.filename, entry.archive)} (attached to {entry.attached_to})"
    return entry.circular_number


def guide_label(entry: CatalogEntry) -> str:
    """How a circular is listed in the agents.md guides: its citation label, or its
    file name when it has no number of its own."""
    if entry.attached_to or has_own_number(entry.circular_number):
        return citation_label(entry)
    return entry.filename


def _identity_tokens(text: str) -> set:
    """Words and numbers, split at letter-digit boundaries, numbers without leading zeros."""
    tokens = re.findall(r"[a-z]+|\d+", (text or "").lower())
    return {str(int(t)) if t.isdigit() else t for t in tokens}


def archive_circular(entries: List[CatalogEntry]) -> Optional[CatalogEntry]:
    """The circular a zip download was published as, among the PDFs unpacked from it.

    It is the PDF whose circular number best matches the download name: zip 667,
    "... NPCI - 2019-20 - RuPay - 003 - RuPay Insurance Program FY 2019-20 ...",
    holds NPCI/2019-20/RuPay/003 and also an older circular, RuPay/2018-19/003.
    None when no number matches well or two match equally.
    """
    if not entries:
        return None
    download = _identity_tokens(Path(entries[0].archive).stem)
    scored = []
    for entry in entries:
        if has_own_number(entry.circular_number):
            number = _identity_tokens(entry.circular_number)
            scored.append((len(number & download) / len(number), entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < ARCHIVE_NUMBER_MATCH:
        return None
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return None
    return scored[0][1]
