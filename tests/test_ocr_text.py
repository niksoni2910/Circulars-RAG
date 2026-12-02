"""Tests for OCR text repair and OCR settings in pageindex_rag/pdf_extractor.py."""

from pathlib import Path

import pytest

from pageindex_rag.pdf_extractor import clean_ocr_text, extract_circular_metadata, extract_pdf_pages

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
