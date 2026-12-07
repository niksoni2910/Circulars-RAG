"""Tests for OCR text repair and OCR settings in pageindex_rag/pdf_extractor.py."""

from pathlib import Path

import pymupdf
import pytest

from pageindex_rag.models import PageContent
from pageindex_rag.ingestion.pdf_extractor import (
    _format_table_markdown,
    clean_ocr_text,
    detect_page_warnings,
    extract_circular_metadata,
    extract_pdf_pages,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_percent_before_a_number_becomes_rupee():
    assert clean_ocr_text("enhanced from %5,000 to 10,000") == "enhanced from ₹5,000 to 10,000"
    assert clean_ocr_text("QR: %300/unit; Soundbox: %750/unit") == "QR: ₹300/unit; Soundbox: ₹750/unit"


def test_percentages_are_left_alone():
    text = "Incentive of 0.03% of value; 50% additional; declines below 5 %"
    assert clean_ocr_text(text) == text


def test_stray_ordinal_marks_before_months_are_removed():
    assert clean_ocr_text('effective 07" August 2026') == "effective 07 August 2026"
    assert clean_ocr_text("dated 2™September 2023 and 10\" January 2024") == "dated 2 September 2023 and 10 January 2024"
    assert clean_ocr_text("disabled on 28” Nov 2025") == "disabled on 28 Nov 2025"
    assert clean_ocr_text("NPCI/UPI/OC-161A/2026-27 1%t October 2026") == "NPCI/UPI/OC-161A/2026-27 1 October 2026"
    assert clean_ocr_text('NPCI/UPI/OC-100B/2026-27 5!" June 2026') == "NPCI/UPI/OC-100B/2026-27 5 June 2026"
    assert clean_ocr_text("21st October 2025") == "21 October 2025"


def test_quotes_not_before_a_month_are_left_alone():
    text = 'the "Payer PSP" sends 5" of text'
    assert clean_ocr_text(text) == text


def test_scanned_sample_keeps_header_and_reading_order():
    # OC 161A in test_files is a scanned PDF (no text layer).
    pdf = next(PROJECT_ROOT.glob("test_files/*161A*.pdf"), None)
    if pdf is None:
        pytest.skip("OC 161A sample not present")
    pages, _ = extract_pdf_pages(pdf)
    first = pages[0].text
    assert "international mobile numbers" in first.lower()
    meta = extract_circular_metadata(pdf, pages)
    assert "161A" in meta.circular_number.replace(" ", "")


def test_format_table_markdown_cleans_cells_and_skips_trivial_grids():
    raw = [
        ["Category", None, "Limit"],
        ["P2P\nDaily", None, "Rs. 1,00,000 | max"],
        [None, None, None],
    ]
    md = _format_table_markdown(raw)
    assert md == (
        "| Category | Limit |\n"
        "| --- | --- |\n"
        "| P2P Daily | Rs. 1,00,000 \\| max |"
    )
    assert _format_table_markdown([["Only one row", "Col 2"]]) == ""
    assert _format_table_markdown([["Col 1"], ["Row 2"]]) == ""


def test_extract_pdf_pages_preserves_native_tables_as_markdown(tmp_path: Path):
    pdf_path = tmp_path / "table_sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "NPCI/UPI/OC No. 999/2026-27")
    page.insert_text((72, 85), "Subject: Sample transaction limits table")

    # Draw a 3x2 bordered table so PyMuPDF find_tables() detects it cleanly.
    x0, y0, col_w, row_h = 72, 110, 180, 26
    for r in range(4):
        y = y0 + r * row_h
        page.draw_line((x0, y), (x0 + 2 * col_w, y))
    for c in range(3):
        x = x0 + c * col_w
        page.draw_line((x, y0), (x, y0 + 3 * row_h))

    cells = [("Limit Type", "Amount"), ("Per Txn", "Rs 10,000"), ("Daily", "Rs 1,00,000")]
    for r, (left, right) in enumerate(cells):
        ty = y0 + r * row_h + 17
        page.insert_text((x0 + 8, ty), left)
        page.insert_text((x0 + col_w + 8, ty), right)

    page.insert_text((72, 220), "Effective immediately for all member banks.")
    doc.save(str(pdf_path))
    doc.close()

    pages, _ = extract_pdf_pages(pdf_path)
    assert len(pages) == 1
    p = pages[0]
    assert p.ocr_used is False
    assert p.table_count == 1
    assert p.extraction_warnings == []
    assert "| Limit Type | Amount |" in p.text
    assert "| Per Txn | Rs 10,000 |" in p.text
    assert p.text.index("Subject: Sample transaction limits table") < p.text.index("| Limit Type | Amount |")
    assert p.text.index("| Daily | Rs 1,00,000 |") < p.text.index("Effective immediately")

    meta = extract_circular_metadata(pdf_path, pages)
    assert meta.table_count == 1
    assert meta.ocr_page_count == 0
    assert meta.flagged_pages == []


def test_detect_page_warnings_and_metadata_aggregation(tmp_path: Path):
    assert "sparse_text" in detect_page_warnings("too short", ocr_used=False)
    assert "ocr_failed" in detect_page_warnings("", ocr_used=False, ocr_failed=True)
    assert "suspect_ocr_currency" in detect_page_warnings(
        "The limit was enhanced from 25,000 to 210,000 per transaction.", ocr_used=True
    )
    assert "suspect_ocr_currency" not in detect_page_warnings(
        "The limit was enhanced from 25,000 to 210,000 per transaction.", ocr_used=False
    )
    assert "high_garble_ratio" in detect_page_warnings(
        "~~~@@@###$$$^^^***~~~@@@###$$$^^^***~~~@@@###$$$^^^***", ocr_used=True
    )

    pages = [
        PageContent(page_number=1, text="Clean page", ocr_used=False, table_count=1, extraction_warnings=[]),
        PageContent(
            page_number=2,
            text="Noisy page",
            ocr_used=True,
            table_count=0,
            extraction_warnings=["suspect_ocr_currency"],
        ),
    ]
    meta = extract_circular_metadata(tmp_path / "OC_1.pdf", pages)
    assert meta.ocr_page_count == 1
    assert meta.table_count == 1
    assert meta.flagged_pages == [2]
