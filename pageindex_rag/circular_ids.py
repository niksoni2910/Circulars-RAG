"""Circular numbers as exact keys: "OC 39", "OC-39", "OC039" and "Circular No. 39" are all "39".

A key is the number without leading zeros plus any letter suffix ("193A"). Keys are
compared whole, so "39" never matches a download id such as "_3919" or "OC 139".
"""

import re
from typing import Set

# OCR sometimes reads "OC" in "UPI/OC" as "UPYOC" or "O0C"; those are left alone.
CIRCULAR_ID_RE = re.compile(
    # A letter suffix joined to the number ("193A", "193a") counts; one after a space
    # counts only as a capital ("193 A"), so "OC 39 a circular" stays "39".
    r"(?<![A-Za-z])(?:OC|Circular)\s*[-–—:]?\s*(?:No\.?\s*)?[-–—:]?\s*0*(\d{1,4})"
    r"(?:([A-Za-z])|\s(?-i:([A-Z])))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _key(match: "re.Match") -> str:
    return f"{int(match.group(1))}{(match.group(2) or match.group(3) or '').upper()}"


def circular_keys(text: str) -> Set[str]:
    """Keys of every circular number in text."""
    return {_key(m) for m in CIRCULAR_ID_RE.finditer(text or "")}
