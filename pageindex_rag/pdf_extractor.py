"""PDF page extraction and NPCI circular metadata parser using PyMuPDF."""

import re
import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import List, Dict, Any, Tuple

import pymupdf

from .models import PageContent, CircularMetadata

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
REF_OC_PATTERN = re.compile(r"\b(?:OC|Circular)\s*(?:No\.?)?\s*(\d+\s*[A-Z]?)\b", re.IGNORECASE)


def make_doc_id(pdf_path: Path) -> str:
    """Create a stable, filesystem-safe document ID from the PDF filename."""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", pdf_path.stem).strip("_")
    short_hash = hashlib.sha1(pdf_path.name.encode("utf-8")).hexdigest()[:8]
    if len(stem) > 70:
        stem = stem[:70].rstrip("_")
    return f"{stem}_{short_hash}"


_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"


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
            raw_text = (page.get_text("text") or "").strip()
            if len(raw_text) < 30:
                try:
                    with _OCR_LOCK:
                        tp = page.get_textpage_ocr(language="eng", dpi=ocr_dpi, full=False)
                        ocr_text = clean_ocr_text((page.get_text("text", textpage=tp) or "").strip())
                    if len(ocr_text) > len(raw_text):
                        raw_text = ocr_text
                        ocr_pages_count += 1
                except Exception as exc:
                    logger.warning(
                        "OCR fallback failed on %s page %d (%s). "
                        "Ensure Tesseract OCR is installed.",
                        pdf_path.name,
                        idx,
                        exc,
                    )

            cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
            pages.append(
                PageContent(
                    page_number=idx,
                    text=cleaned,
                    char_count=len(cleaned),
                    word_count=len(cleaned.split()),
                )
            )

    if ocr_pages_count:
        logger.info("Applied Tesseract OCR to %d/%d page(s) of '%s'.", ocr_pages_count, len(pages), pdf_path.name)

    return pages, toc


def extract_circular_metadata(pdf_path: Path, pages: List[PageContent]) -> CircularMetadata:
    """Extract circular number, date, subject, and cross-references from page 1 & filename."""
    first_page_text = pages[0].text if pages else ""
    full_text_head = "\n".join(p.text for p in pages[:2])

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

    # Referenced circulars (e.g. addendums referencing earlier OCs)
    refs_found = set()
    own_num_match = re.search(r"\b(\d+[A-Z]?)\b", circular_number)
    own_num = own_num_match.group(1).upper() if own_num_match else ""
    for m in REF_OC_PATTERN.finditer(full_text_head):
        num = re.sub(r"\s+", "", m.group(1)).upper()
        if num and num != own_num:
            refs_found.add(f"OC {num}")

    return CircularMetadata(
        doc_id=make_doc_id(pdf_path),
        filename=pdf_path.name,
        circular_number=circular_number,
        date=date_str,
        subject=subject,
        references=sorted(refs_found),
        page_count=len(pages),
    )
