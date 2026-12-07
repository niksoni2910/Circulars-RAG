"""PDF page extraction and NPCI circular metadata parser using PyMuPDF."""

import re
import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import List, Any, Tuple

import pymupdf

from ..models import PageContent, CircularMetadata

logger = logging.getLogger(__name__)
_OCR_LOCK = threading.Lock()


def _configure_tesseract() -> None:
    """Pick up the standard Windows Tesseract install when it is not on PATH."""
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tesseract-OCR",
    ]
    for install_dir in candidates:
        tessdata = install_dir / "tessdata"
        if (install_dir / "tesseract.exe").exists() and (tessdata / "eng.traineddata").exists():
            os.environ.setdefault("TESSDATA_PREFIX", str(tessdata))
            os.environ["PATH"] = str(install_dir) + os.pathsep + os.environ.get("PATH", "")
            return


_configure_tesseract()

# Patterns tailored to NPCI / RBI UPI and RuPay circulars
CIRCULAR_NO_PATTERNS = [
    re.compile(r"(NPCI/UPI/OC\s*(?:No\.?|no\.?)?\s*[\dA-Za-z\-/]+(?:/\d{4}-\d{2,4})?)", re.IGNORECASE),
    re.compile(r"(NPCI/[A-Z]+/OC\s*(?:No\.?|no\.?)?\s*[\dA-Za-z\-/]+)", re.IGNORECASE),
    re.compile(r"\b((?:UPI\s+)?OC\s*(?:No\.?)?\s*\d+[A-Z]?(?:\s*/\s*\d{4}-\d{2,4})?)\b", re.IGNORECASE),
]

DATE_PATTERNS = [
    re.compile(
        r"\b(\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r",?\s+\d{4})\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"),
]

SUBJECT_PATTERN = re.compile(r"(?:Subject|Sub)\s*[:\-]\s*(.+)", re.IGNORECASE)


def make_doc_id(pdf_path: Path) -> str:
    """Create a stable, filesystem-safe document ID from the PDF filename."""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", pdf_path.stem).strip("_")
    short_hash = hashlib.sha1(pdf_path.name.encode("utf-8")).hexdigest()[:8]
    if len(stem) > 70:
        stem = stem[:70].rstrip("_")
    return f"{stem}_{short_hash}"


_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_SUSPECT_OCR_CURRENCY_RE = re.compile(
    r"(?:\b(?:from|to|rs\.?|inr|limit|cap|up\s+to|of)\s+[2Z]\d{1,3}(?:,\d{3})+(?:/-)?\b|\b[2Z]\d{1,2},\d{3}/-)",
    re.IGNORECASE,
)
_ALLOWED_SYMBOL_RE = re.compile(r"[^\w.,;:%₹/\-()\[\]|'\"&+@]")


def _format_table_markdown(raw_rows: List[List[Any]]) -> str:
    """Convert extracted table cells into a clean Markdown table, or '' if trivial."""
    if not raw_rows:
        return ""
    width = max((len(row) for row in raw_rows), default=0)
    if width < 2:
        return ""
    rows: List[List[str]] = []
    for raw in raw_rows:
        cells = [" ".join(str(c or "").split()).replace("|", r"\|") for c in raw]
        cells.extend([""] * (width - len(cells)))
        if any(cells):
            rows.append(cells)
    if len(rows) < 2:
        return ""
    kept_cols = [col for col in range(width) if any(row[col] for row in rows)]
    if len(kept_cols) < 2:
        return ""
    trimmed = [[row[col] for col in kept_cols] for row in rows]
    header = "| " + " | ".join(trimmed[0]) + " |"
    divider = "| " + " | ".join("---" for _ in kept_cols) + " |"
    body = ["| " + " | ".join(row) + " |" for row in trimmed[1:]]
    return "\n".join([header, divider, *body])


def _extract_page_text_with_tables(page: Any) -> Tuple[str, int]:
    """Extract page text, replacing native PDF tables with Markdown tables in reading order."""
    raw_text = (page.get_text("text") or "").strip()
    if len(raw_text) < 30:
        return raw_text, 0

    try:
        raw_tables = page.find_tables().tables
    except Exception:
        return raw_text, 0

    tables: List[Tuple[Any, str]] = []
    for table in raw_tables:
        try:
            md = _format_table_markdown(table.extract())
        except Exception:
            continue
        if md:
            tables.append((pymupdf.Rect(table.bbox), md))
    if not tables:
        return raw_text, 0

    items: List[Tuple[float, float, str]] = []
    for block in page.get_text("blocks"):
        if len(block) < 7 or block[6] != 0:
            continue
        block_text = re.sub(r"[ \t]+\n", "\n", str(block[4])).strip()
        if not block_text:
            continue
        rect = pymupdf.Rect(block[:4])
        area = max(rect.get_area(), 1e-6)
        if any(rect.intersects(trect) and (rect & trect).get_area() / area > 0.5 for trect, _ in tables):
            continue
        items.append((float(block[1]), float(block[0]), block_text))

    for trect, md in tables:
        items.append((float(trect.y0), float(trect.x0), md))

    items.sort(key=lambda item: (item[0], item[1]))
    return "\n\n".join(item[2] for item in items), len(tables)


def detect_page_warnings(text: str, ocr_used: bool = False, ocr_failed: bool = False) -> List[str]:
    """Flag sparse pages, OCR failures, and likely OCR misreadings of currency/symbols."""
    warnings: List[str] = []
    if ocr_failed:
        warnings.append("ocr_failed")
    stripped = (text or "").strip()
    if len(stripped) < 30:
        warnings.append("sparse_text")
    if ocr_used and stripped:
        if _SUSPECT_OCR_CURRENCY_RE.search(stripped):
            warnings.append("suspect_ocr_currency")
        non_ws = re.sub(r"\s+", "", stripped)
        if len(non_ws) >= 40:
            noisy = len(_ALLOWED_SYMBOL_RE.findall(non_ws))
            if noisy / len(non_ws) > 0.12:
                warnings.append("high_garble_ratio")
    return warnings


def clean_ocr_text(text: str) -> str:
    """Repair OCR misreadings that are common in NPCI circulars and safe to undo.

    - Tesseract's English data has no rupee sign; it often reads "₹" as "%".
      A "%" directly before a digit is never a percentage, so it becomes "₹".
      ("₹" read as "2" or "Z" cannot be told apart from text and is left alone.)
    - Superscript ordinals before a month come out as stray marks:
      07" August, 2™September, 1%t October, 5!" June. They become 07 August,
      2 September, 1 October, 5 June.
    """
    text = re.sub(
        r"\b(\d{1,2})(?:st|nd|rd|th|[^\w\s]{1,3}[a-z]{0,2}|[a-z]{1,2}[^\w\s]{1,3})\s*(?=" + _MONTHS + r"\b)",
        r"\1 ",
        text,
    )
    text = re.sub(r"%(?=\d)", "₹", text)
    return text


def extract_pdf_pages(pdf_path: Path, ocr_dpi: int = 300) -> Tuple[List[PageContent], List[List[Any]]]:
    """
    Extract 1-based physical pages and embedded PDF bookmarks (TOC) from a PDF.
    Automatically falls back to PyMuPDF + Tesseract OCR on scanned/image-only pages.

    OCR settings were chosen by comparing them on scanned NPCI circulars:
    - full=False (OCR the page images only) keeps the header line with the
      circular number and date, which full-page OCR often drops.
    - Text is read in Tesseract's own line order; sort=True reorders words by
      position and scrambles many scanned pages.
    - 300 dpi reads amounts and the rupee sign far more reliably than 150 dpi.

    Returns:
        (pages, toc) where toc is PyMuPDF's list of [level, title, page_number].
    """
    pages: List[PageContent] = []
    ocr_pages_count = 0
    with pymupdf.open(str(pdf_path)) as doc:
        toc = doc.get_toc(simple=True) or []
        for idx, page in enumerate(doc, start=1):
            raw_text, table_count = _extract_page_text_with_tables(page)
            ocr_used = False
            ocr_failed = False
            if len(raw_text) < 30:
                try:
                    with _OCR_LOCK:
                        tp = page.get_textpage_ocr(language="eng", dpi=ocr_dpi, full=False)
                        ocr_text = clean_ocr_text((page.get_text("text", textpage=tp) or "").strip())
                    if len(ocr_text) > len(raw_text):
                        raw_text = ocr_text
                        ocr_used = True
                        ocr_pages_count += 1
                    elif not ocr_text:
                        ocr_failed = True
                except Exception as exc:
                    ocr_failed = True
                    logger.warning(
                        "OCR fallback failed on %s page %d (%s). "
                        "Ensure Tesseract OCR is installed.",
                        pdf_path.name,
                        idx,
                        exc,
                    )

            cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
            warnings = detect_page_warnings(cleaned, ocr_used=ocr_used, ocr_failed=ocr_failed)
            pages.append(
                PageContent(
                    page_number=idx,
                    text=cleaned,
                    ocr_used=ocr_used,
                    table_count=table_count,
                    extraction_warnings=warnings,
                )
            )

    if ocr_pages_count:
        logger.info("Applied Tesseract OCR to %d/%d page(s) of '%s'.", ocr_pages_count, len(pages), pdf_path.name)

    return pages, toc


def extract_circular_metadata(pdf_path: Path, pages: List[PageContent]) -> CircularMetadata:
    """Extract circular number, date and subject from page 1 and the filename."""
    first_page_text = pages[0].text if pages else ""

    # Circular number
    circular_number = ""
    for pat in CIRCULAR_NO_PATTERNS:
        m = pat.search(first_page_text)
        if m:
            circular_number = re.sub(r"\s+", " ", m.group(1)).strip()
            break
    if not circular_number:
        # Fallback to filename
        m = re.search(r"(?:Circular|OC)\s*(?:No\.?)?\s*(\d+[A-Z]?)", pdf_path.stem, re.IGNORECASE)
        if m:
            circular_number = f"OC {m.group(1).upper()}"

    # Date
    date_str = ""
    for pat in DATE_PATTERNS:
        m = pat.search(first_page_text)
        if m:
            date_str = re.sub(r"\s+", " ", m.group(1)).strip()
            break

    # Subject
    subject = ""
    m_sub = SUBJECT_PATTERN.search(first_page_text)
    if m_sub:
        subject = m_sub.group(1).strip()
        # Clean up if subject wrapped across lines before Dear Sir/Madam or blank line
        lines = first_page_text[m_sub.start() :].splitlines()
        collected = []
        for i, line in enumerate(lines[:4]):
            s = line.strip()
            if i == 0:
                s = SUBJECT_PATTERN.sub(r"\1", s).strip()
            elif not s or re.match(r"^(Dear|With reference|Background|UPI\s)", s, re.IGNORECASE):
                break
            collected.append(s)
        subject = " ".join(collected).strip()

    if not subject:
        subject = pdf_path.stem


    return CircularMetadata(
        doc_id=make_doc_id(pdf_path),
        filename=pdf_path.name,
        circular_number=circular_number,
        date=date_str,
        subject=subject,
        page_count=len(pages),
        ocr_page_count=sum(1 for p in pages if p.ocr_used),
        table_count=sum(p.table_count for p in pages),
        flagged_pages=[p.page_number for p in pages if p.extraction_warnings],
    )
