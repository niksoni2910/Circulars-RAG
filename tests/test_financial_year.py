"""Tests for financial years: parsing, catalog grouping, shortlist and Stage 1 blocks."""

import json
from pathlib import Path

import pytest

from pageindex_rag import financial_year as fy
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.models import CatalogEntry, CircularMetadata, DocumentTree, PageContent


@pytest.mark.parametrize("number, expected", [
    ("NPCI/UPI/OC No. 194/2023-24", "FY 2023-24"),
    ("NPCI/2023-24/RuPay/015", "FY 2023-24"),
    ("NPCI/UPI/OC-100A/2022-2023", "FY 2022-23"),
    ("NPCI/UPI/OC No. 104/2020-214", "FY 2020-21"),  # OCR added a digit
    ("NPCI/UPI/OC No. 104/2020-23", None),  # not a one-year range
    ("OC 226", None),
])
def test_financial_year_from_circular_number(number, expected):
    assert fy.from_range_text(number) == expected


@pytest.mark.parametrize("date, expected", [
    ("12 May 2025", "FY 2025-26"),
    ("March 28, 2024", "FY 2023-24"),
    ("1st April 2024", "FY 2024-25"),
    ("15th February, 2023", "FY 2022-23"),
    ("02/03/2023", "FY 2022-23"),  # day first: 2 March 2023
    ("N/A", None),
    ("2024", None),  # a year without a month cannot be placed
])
def test_financial_year_from_date(date, expected):
    assert fy.from_date(date) == expected


@pytest.mark.parametrize("text, expected", [
    ("FY 25-26", "FY 2025-26"),
    ("FY25-26 ", "FY 2025-26"),
    ("RuPay_OC039_FY25_26_Facility_to_reset_password", "FY 2025-26"),
    ("UPI - OC No. 193A - FY 2025-26 - Compliance", "FY 2025-26"),
    ("financial year 2024-25", "FY 2024-25"),
    ("Annexure C - Claim form_699.pdf", None),
])
def test_financial_year_from_labels_and_names(text, expected):
    assert fy.from_range_text(text, require_prefix=True) == expected


def test_number_and_date_win_over_a_website_label():
    # OC 193A is listed under FY 25-26 on the website, but was issued in FY 2024-25.
    assert fy.resolve("NPCI/UPI/OC 193A/2024-25", "10 September 2024", ["FY 25-26"]) == "FY 2024-25"
    assert fy.resolve("N/A", "10 September 2024", ["FY 25-26"]) == "FY 2024-25"
    assert fy.resolve("N/A", "N/A", ["FY 25-26", "OC 193A.pdf"]) == "FY 2025-26"
    assert fy.resolve("N/A", "N/A", ["", "Claim form.pdf"]) == fy.UNDATED


def _entry(doc_id: str, number: str, date: str, subject: str, filename: str = "") -> CatalogEntry:
    return CatalogEntry(doc_id=doc_id, filename=filename or f"{doc_id}.pdf", product="upi",
                        circular_number=number, date=date, subject=subject)


def test_corpus_tree_is_grouped_by_product_then_topic_then_financial_year(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([
        _entry("oc-194", "NPCI/UPI/OC No. 194/2023-24", "29 March 2024", "UPI Lite features"),
        _entry("oc-200", "NPCI/UPI/OC No. 200/2024-25", "2 April 2024", "UPI Lite limit"),
        _entry("claim", "N/A", "N/A", "Claim form"),
    ])
    root = json.loads(catalog.corpus_tree_path.read_text(encoding="utf-8"))

    [upi] = root["children"]
    assert (upi["node_type"], upi["title"]) == ("product_group", "UPI circulars")
    topics = {group["title"]: group for group in upi["children"]}
    lite = topics["UPI Lite, Circle & 123Pay"]
    assert lite["node_type"] == "topic_group"
    assert [g["title"] for g in lite["children"]] == [
        "Circulars of FY 2024-25 (April 2024 to March 2025)",
        "Circulars of FY 2023-24 (April 2023 to March 2024)",
    ]
    assert lite["children"][0]["node_type"] == "financial_year_group"
    assert lite["children"][0]["financial_year"] == "FY 2024-25"
    assert [g["title"] for g in topics["General UPI"]["children"]] == [
        "Circulars with no issue date or financial year found"
    ]
    by_id = {e.doc_id: e.financial_year for e in catalog.load_catalog()}
    assert by_id == {"oc-194": "FY 2023-24", "oc-200": "FY 2024-25", "claim": fy.UNDATED}


def test_saving_a_tree_records_its_financial_year(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    meta = CircularMetadata(doc_id="manual", filename="User manual.pdf", product="rupay",
                            circular_number="N/A", date="N/A", subject="Reset password",
                            financial_year="FY 25-26")  # the manifest label, the only source
    catalog.save_document_tree(DocumentTree(metadata=meta, pages=[PageContent(page_number=1, text="x")]))

    assert catalog.load_document_tree("manual").metadata.financial_year == "FY 2025-26"
    assert catalog.load_catalog()[0].financial_year == "FY 2025-26"


def test_manifest_labels_fill_only_undated_entries(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([
        _entry("claim", "N/A", "N/A", "Claim form"),
        _entry("oc-194", "NPCI/UPI/OC No. 194/2023-24", "29 March 2024", "UPI Lite features"),
    ])
    changed = catalog.fill_from_manifest({"claim": "FY 18-19", "oc-194": "FY 24-25"}, {})

    assert changed == 1
    by_id = {e.doc_id: e.financial_year for e in catalog.load_catalog()}
    assert by_id == {"claim": "FY 2018-19", "oc-194": "FY 2023-24"}
