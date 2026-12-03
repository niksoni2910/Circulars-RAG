"""Indian financial year (April to March) of a circular, written "FY 2025-26".

Sources, most reliable first:
1. The circular number, e.g. "NPCI/UPI/OC No. 194/2023-24" or "NPCI/2023-24/RuPay/015".
2. The issue date: April 2025 to March 2026 is FY 2025-26.
3. Other text, e.g. the downloader's year label "FY 25-26" or a filename with
   "FY_2024_25". On the NPCI website these follow the listing, not the circular:
   of 310 indexed circulars with a date, 77 were listed under a different year
   than their number and date show, so they are used only when 1 and 2 give nothing.
"""

import re
from typing import Iterable, Optional, Set

UNDATED = "Undated"

_MONTHS = {
    name: number
    for number, names in enumerate(
        (("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
         ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
         ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
         ("dec", "december")),
        start=1,
    )
    for name in names
}

# "2023-24", "2023-2024", "2023/24"; OCR sometimes adds a digit ("2020-214").
_LONG_RANGE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[-–/_]\s*(\d{2,4})")
# "FY 25-26", "FY25-26", "FY_2024_25", "FY 2024-25", "F.Y. 24-25", "financial year 2024-25".
_FY_RANGE = re.compile(
    r"(?<![A-Za-z])(?:F\.?\s*Y\.?|financial\s+year|fiscal\s+year)\s*[-:_]?\s*((?:19|20)?\d{2})\s*[-–/_]\s*(\d{2,4})",
    re.IGNORECASE,
)
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-]((?:19|20)\d{2})(?!\d)")
_MONTH_WORD = re.compile(r"[a-z]+", re.IGNORECASE)


def label(start_year: int) -> str:
    """FY label for the year that starts in April of start_year."""
    return f"FY {start_year}-{(start_year + 1) % 100:02d}"


def _start_from_pair(first: str, second: str) -> Optional[int]:
    """Start year if first-second is a one-year range such as 2023-24 or 23-24."""
    start = int(first) if len(first) == 4 else 2000 + int(first)
    end = (start + 1) % 100
    # Accept "24", "2024" and OCR slips such as "214" that begin with the end year.
    if second[:2] == f"{end:02d}" or second[:4] == str(start + 1):
        return start
    return None


def from_range_text(text: str, require_prefix: bool = False) -> Optional[str]:
    """FY written as a year range, e.g. "2023-24" or "FY 25-26".

    With require_prefix, only ranges introduced by "FY" or "financial year" count,
    which avoids reading numbers such as "10-11" in a title as a year.
    """
    text = text or ""
    for match in _FY_RANGE.finditer(text):
        start = _start_from_pair(match.group(1), match.group(2))
        if start:
            return label(start)
    if require_prefix:
        return None
    for match in _LONG_RANGE.finditer(text):
        start = _start_from_pair(match.group(1), match.group(2))
        if start:
            return label(start)
    return None


def named_in(text: str) -> Set[str]:
    """FY labels a question names as a year range: "FY 2025-26", "2023-24", "FY25-26"."""
    found = set()
    for pattern in (_FY_RANGE, _LONG_RANGE):
        for match in pattern.finditer(text or ""):
            start = _start_from_pair(match.group(1), match.group(2))
            if start:
                found.add(label(start))
    return found


def from_date(date: str) -> Optional[str]:
    """FY of an issue date such as "12 May 2025", "March 28, 2024" or "02/03/2023" (day first)."""
    date = date or ""
    numeric = _NUMERIC_DATE.search(date)
    if numeric:
        month, year = int(numeric.group(2)), int(numeric.group(3))
    else:
        year_match = _YEAR.search(date)
        month = next(
            (_MONTHS[w.lower()] for w in _MONTH_WORD.findall(date) if w.lower() in _MONTHS),
            None,
        )
        if not year_match or month is None:
            return None
        year = int(year_match.group(1))
    if not 1 <= month <= 12:
        return None
    return label(year if month >= 4 else year - 1)


def resolve(circular_number: str = "", date: str = "", fallbacks: Iterable[str] = ()) -> str:
    """Best FY label for a circular, or UNDATED. See the module docstring for the order."""
    found = from_range_text(circular_number) or from_date(date)
    if found:
        return found
    for text in fallbacks:
        if text and text != UNDATED:
            found = from_range_text(text, require_prefix=True) or from_range_text(text)
            if found:
                return found
    return UNDATED


def sort_key(fy: str) -> int:
    """Newest first when sorted in reverse; Undated last."""
    match = _YEAR.search(fy or "")
    return int(match.group(1)) if match and fy != UNDATED else -1


def title(fy: str) -> str:
    """Heading for a financial-year group in a topic guide."""
    start = sort_key(fy)
    if start < 0:
        return "Circulars with no issue date or financial year found"
    return f"Circulars of {fy} (April {start} to March {start + 1})"
