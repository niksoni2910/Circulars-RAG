"""Tests for PDFs from a zip download attached to the zip's circular."""

from pathlib import Path
from typing import Any, Dict, List

from pageindex_rag.answering import relabel_attachment_citations
from pageindex_rag.ingestion.archives import unpacked_name
from pageindex_rag.catalog import (
    PageIndexCatalog,
    archive_circular,
    citation_label,
    entry_circular_keys,
)
from pageindex_rag.common.circular_ids import circular_keys
from pageindex_rag.config import LLMConfig, PipelineConfig
from pageindex_rag.models import CatalogEntry, CircularMetadata, DocumentTree, PageContent, PageNode
from pageindex_rag.library import Route
from pageindex_rag.retrieval import VectorlessRetriever

OC039_ZIP = "RuPay - OC039 - FY25-26 - Facility to reset password_3785.zip"
INSURANCE_ZIP = ("23-May-2019 - NPCI - 2019-20 - RuPay - 003 - RuPay Insurance Program "
                 "FY 2019-20 - RuPay Non Premium Cards_667.zip")


def _entry(doc_id: str, archive: str, inner: str, number: str = "N/A", date: str = "N/A",
           subject: str = "") -> CatalogEntry:
    return CatalogEntry(doc_id=doc_id, filename=unpacked_name(Path(archive), inner), product="rupay",
                        circular_number=number, date=date, subject=subject or inner, archive=archive)


def _oc039_entries() -> List[CatalogEntry]:
    return [
        _entry("oc39", OC039_ZIP, "OC39 Facility to reset password.pdf",
               number="NPCI/RuPay/OC-39/FY 25-26", date="25 September 2025",
               subject="Facility to Reset Password & Unblock User ID"),
        _entry("manual", OC039_ZIP, "NFS_RuPay_iRGCS Automated Reset Password - User Manual V_1.0.pdf",
               subject="NFS, RuPay & iRGCS Password Reset User Manual"),
    ]


def test_the_zip_circular_is_the_one_whose_number_matches_the_download_name():
    entries = [
        _entry("program", INSURANCE_ZIP, "RuPay Insurance Program FY 2019-20.pdf", number="NPCI/2019-20/RuPay/003"),
        _entry("older", INSURANCE_ZIP, "RuPay Insurance Program FY 2018-19.pdf", number="RuPay/ 2018-19/ 003"),
        _entry("annexure-c", INSURANCE_ZIP, "Annexure C - Claim form 2019-20.pdf"),
    ]
    assert archive_circular(entries).doc_id == "program"
    assert archive_circular(_oc039_entries()).doc_id == "oc39"
    # No number matching the download name: nothing is chosen.
    assert archive_circular(entries[1:]) is None


def test_pdfs_without_a_number_are_attached_and_take_the_circular_date(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog(_oc039_entries())
    by_id = {e.doc_id: e for e in catalog.load_catalog()}
    manual, circular = by_id["manual"], by_id["oc39"]

    assert manual.attached_to == "NPCI/RuPay/OC-39/FY 25-26"
    assert manual.attached_to_doc_id == "oc39"
    assert manual.date == "25 September 2025"
    assert manual.financial_year == "FY 2025-26"
    assert manual.circular_number == "N/A"  # its own number is not invented
    assert circular.attached_to == ""
    assert citation_label(manual) == (
        "NFS_RuPay_iRGCS Automated Reset Password - User Manual V_1.0 (attached to NPCI/RuPay/OC-39/FY 25-26)"
    )
    assert citation_label(circular) == "NPCI/RuPay/OC-39/FY 25-26"


def test_a_pdf_with_its_own_number_is_not_attached(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([
        _entry("program", INSURANCE_ZIP, "RuPay Insurance Program FY 2019-20.pdf", number="NPCI/2019-20/RuPay/003"),
        _entry("older", INSURANCE_ZIP, "RuPay Insurance Program FY 2018-19.pdf", number="RuPay/ 2018-19/ 003",
               date="1 June 2018"),
        _entry("declaration", INSURANCE_ZIP, "Annexure D - Declaration form 2019-20.pdf", number="Not Specified"),
    ])
    by_id = {e.doc_id: e for e in catalog.load_catalog()}
    assert by_id["older"].attached_to == ""
    assert by_id["declaration"].attached_to == "NPCI/2019-20/RuPay/003"


def test_a_circular_number_names_the_circular_and_its_attachment(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    others = [CatalogEntry(doc_id=f"upi-{i}", filename=f"UPI OC {100 + i}.pdf", product="upi",
                           circular_number=f"NPCI/UPI/OC No. {100 + i}/2024-25", subject=f"UPI change {i}")
              for i in range(30)]
    catalog.save_catalog(_oc039_entries() + others)

    asked = circular_keys("What does RuPay OC 39 say about the OTP sent by email?")
    named = {e.doc_id for e in catalog.load_catalog() if asked & entry_circular_keys(e)}

    assert named == {"oc39", "manual"}
    guide = catalog.library_dir / "rupay"
    listed = "\n".join(path.read_text(encoding="utf-8") for path in guide.glob("*/agents.md"))
    assert "NFS_RuPay_iRGCS Automated Reset Password - User Manual V_1.0 (attached to" in listed


def test_manifest_adds_the_zip_to_entries_indexed_before(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    entries = _oc039_entries()
    catalog.save_catalog([e.model_copy(update={"archive": ""}) for e in entries])
    assert all(not e.attached_to for e in catalog.load_catalog())

    changed = catalog.fill_from_manifest({}, {"oc39": OC039_ZIP, "manual": OC039_ZIP})

    assert changed == 2
    assert {e.doc_id: e.attached_to_doc_id for e in catalog.load_catalog()} == {"oc39": "", "manual": "oc39"}


class _OneDocLLM:
    """Tree search picks node 0001."""

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        return {"thinking": "", "node_list": [{"node_id": "0001", "reason": "steps"}]}


def test_citations_of_an_attachment_name_its_circular(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    for entry in _oc039_entries():
        meta = CircularMetadata(doc_id=entry.doc_id, filename=entry.filename, product="rupay",
                                circular_number=entry.circular_number, date=entry.date,
                                subject=entry.subject, archive=entry.archive, page_count=1)
        node = PageNode(node_id="0001", title="Steps", start_index=1, end_index=1, summary="Reset steps")
        catalog.save_document_tree(DocumentTree(metadata=meta, structure=[node],
                                                pages=[PageContent(page_number=1, text="Enter the OTP.")]))
    config = PipelineConfig(llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m"),
                            output_dir=tmp_path / "pageindex")
    config.retrieval.max_docs_to_retrieve = 1
    retriever = VectorlessRetriever(config, _OneDocLLM(), catalog)
    manual = next(e for e in catalog.load_catalog() if e.doc_id == "manual")
    retriever.navigator.route = lambda question: Route()
    retriever.navigator.choose_circulars = lambda question, route, max_docs, *rest: (["manual"], [])

    result = retriever.retrieve("How is the OTP entered?")

    [page] = result.pages_context
    assert page["circular_number"] == citation_label(manual)
    assert page["date"] == "25 September 2025"
    assert result.retrieved_nodes[0].circular_number == citation_label(manual)


def test_citations_of_attachment_pages_under_the_circular_number_are_corrected():
    manual = "User Manual V_1.0 (attached to NPCI/RuPay/OC-39/FY 25-26)"
    pages = [
        {"circular_number": "NPCI/RuPay/OC-39/FY 25-26", "filename": "c.pdf", "page_number": p} for p in (1, 2)
    ] + [
        {"circular_number": manual, "attached_to": "NPCI/RuPay/OC-39/FY 25-26", "filename": "m.pdf",
         "page_number": p} for p in (1, 2, 5, 6, 7, 8)
    ]
    answer = ("Select OTP [NPCI/RuPay/OC-39/FY 25-26, p. 6]. Enter it [NPCI/RuPay/OC-39/FY 25-26, p. 7, p. 8]. "
              "Live from 30 September [NPCI/RuPay/OC-39/FY 25-26, p. 1]. "
              "Not in context [NPCI/RuPay/OC-39/FY 25-26, p. 11]. Other [NPCI/UPI/OC No. 1/2024-25, p. 6].")

    fixed = relabel_attachment_citations(answer, pages)

    assert fixed == (f"Select OTP [{manual}, p. 6]. Enter it [{manual}, p. 7, p. 8]. "
                     "Live from 30 September [NPCI/RuPay/OC-39/FY 25-26, p. 1]. "
                     "Not in context [NPCI/RuPay/OC-39/FY 25-26, p. 11]. Other [NPCI/UPI/OC No. 1/2024-25, p. 6].")
