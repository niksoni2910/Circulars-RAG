"""Circular numbers as exact keys: "OC 39", "OC-39", "OC039" and "Circular No. 39" are all "39".

A key is the number without leading zeros plus any letter suffix ("193A"). Keys are
compared whole, so "39" never matches a download id such as "_3919" or "OC 139".
"""

import re
from typing import Set, Tuple

# OCR sometimes reads "OC" as "0C" ("NPCI/UPI/2019-20/0C/76"), which counts; "UPYOC"
# and "O0C" are left alone. "OC/161" and "OC.163A" are written in circular numbers.
CIRCULAR_ID_RE = re.compile(
    # A letter suffix joined to the number ("193A", "193a") counts; one after a space
    # counts only as a capital ("193 A"), so "OC 39 a circular" stays "39".
    r"(?<![A-Za-z])(?:OC|(?<![0-9])0C|Circular)\s*[-–—:./]?\s*(?:No\.?\s*)?[-–—:]?\s*0*(\d{1,4})"
    r"(?:([A-Za-z])|\s(?-i:([A-Z])))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _key(match: "re.Match") -> str:
    return f"{int(match.group(1))}{(match.group(2) or match.group(3) or '').upper()}"


def circular_keys(text: str) -> Set[str]:
    """Keys of every circular number in text."""
    return {_key(m) for m in CIRCULAR_ID_RE.finditer(text or "")}


def first_circular_key(text: str) -> str:
    """Key of the first circular number in text, or ""."""
    match = CIRCULAR_ID_RE.search(text or "")
    return _key(match) if match else ""


def split_key(key: str) -> Tuple[str, str]:
    """("94", "A") for "94A"; ("94", "") for "94"."""
    return key.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), key[len(key.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")):]
