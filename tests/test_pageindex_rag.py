"""Unit and integration tests for Circulars PageIndex RAG."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from pageindex_rag.config import PipelineConfig, LLMConfig
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.llm_client import extract_json
from pageindex_rag.manifest_sync import plan_sync
from pageindex_rag.models import CatalogEntry
from pageindex_rag.pdf_extractor import extract_pdf_pages, extract_circular_metadata
from pageindex_rag.topics import classify_topics, infer_product
from pipeline import CircularsRAGPipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_FILES_DIR = PROJECT_ROOT / "test_files"

# Sample circular used by the PDF and end-to-end tests. OC 242 has a clean text
# layer; some other samples in test_files/ extract as scrambled text.
SAMPLE_OC = "242"
SAMPLE_CIRCULAR_NUMBER = "NPCI/UPI/OC No. 242/2026-27"


def _sample_pdf() -> Path:
    matches = sorted(TEST_FILES_DIR.glob(f"*OC {SAMPLE_OC} *.pdf"))
    assert matches, f"Expected the OC {SAMPLE_OC} sample PDF in test_files/"
    return matches[0]


class MockLLMClient:
    """Deterministic mock LLM client for testing PageIndex indexing & 2-stage retrieval."""

    def __init__(self, target_doc_id: str):
        self.target_doc_id = target_doc_id
        self.calls: List[str] = []

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        user_msg = messages[-1]["content"]
        self.calls.append("chat")
        if "Retrieved Circular Pages" in user_msg:
            return (
                "The UPI Vyapaar Saksham Scheme targets small merchants in Tier 3 to Tier 6 centres "
                f"[{SAMPLE_CIRCULAR_NUMBER}, p. 1]."
            )
        return "Summary of circular section."

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Any:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        self.calls.append("chat_json")

        if "continuing a PageIndex hierarchical tree" in sys_msg:
            # Multi-pass indexing: one node per batch of pages.
            first, last = map(int, re.search(r"Next pages \((\d+)-(\d+)\)", user_msg).groups())
            return {
                "structure": [
                    {
                        "title": f"Scheme Details (pages {first}-{last})",
                        "start_index": first,
                        "end_index": last,
                        "summary": "Scheme operating details.",
                        "nodes": [],
                    }
                ]
            }

        if "document structuring expert" in sys_msg:
            # Covers every page in this pass; long PDFs send only the first batch here.
            pages_in_pass = int(re.search(r"Total Pages: (\d+)", user_msg).group(1))
            return {
                "circular_number": SAMPLE_CIRCULAR_NUMBER,
                "date": "11th November 2026",
                "subject": "UPI Vyapaar Saksham Scheme for Promoting UPI Acceptance among Small Merchants",
                "doc_description": "Introduces a scheme to expand UPI acceptance among small merchants.",
                "structure": [
                    {
                        "title": "Scheme Overview",
                        "start_index": 1,
                        "end_index": pages_in_pass,
                        "summary": "Scheme objectives, eligible merchants, and incentives.",
                        "nodes": [],
                    }
                ],
            }

        if "vectorless document router" in sys_msg:
            # The catalog holds only the sample circular, numbered [1].
            assert "[1] " in user_msg
            return {"ratings": {"1": 3}}

        if "PageIndex vectorless tree search" in sys_msg:
            return {
                "thinking": "Node 0001 covers the scheme overview.",
                "node_list": [
                    {"node_id": "0001", "reason": "Describes which merchants the scheme targets."}
                ],
            }

        raise AssertionError(f"Unexpected prompt in MockLLMClient: {sys_msg[:100]}")


def test_extract_json_handles_markdown_fences():
    raw = 'Here is the JSON:\n```json\n{"a": 1, "b": [2, 3]}\n```\nDone.'
    assert extract_json(raw) == {"a": 1, "b": [2, 3]}


def test_pdf_and_circular_metadata_extraction():
    sample_pdf = _sample_pdf()
    pages, toc = extract_pdf_pages(sample_pdf)
    assert len(pages) >= 1
    assert pages[0].page_number == 1
    assert pages[0].word_count > 20

    meta = extract_circular_metadata(sample_pdf, pages)
    assert meta.doc_id
    assert meta.page_count == len(pages)
    assert SAMPLE_OC in meta.circular_number


def test_heuristic_indexing_and_catalog(tmp_path: Path):
    cfg = PipelineConfig(
        llm=LLMConfig(api_key="", base_url="https://api.openai.com/v1"),
        input_dir=TEST_FILES_DIR,
        output_dir=tmp_path / "pageindex",
    )
    rag = CircularsRAGPipeline(config=cfg)
    pdfs = sorted(TEST_FILES_DIR.glob("*.pdf"))

    for pdf in pdfs:
        tree = rag.index_pdf(pdf, use_llm=False)
        assert tree.indexing_mode == "heuristic"
        assert len(tree.structure) >= 1
        assert tree.structure[0].node_id == "0001"
        assert tree.structure[0].start_index == 1

    stats = rag.get_stats()
    assert stats["total_indexed"] == len(pdfs)
    assert stats["heuristic_indexed"] == len(pdfs)
    assert (tmp_path / "pageindex" / "corpus_tree.json").exists()


def test_catalog_groups_topics_and_resolves_references(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    base = CatalogEntry(
        doc_id="oc-56",
        filename="Circular 56.pdf",
        circular_number="NPCI/UPI/OC No. 56/2018-19",
        date="12 July 2018",
        subject="Rollout of UPI 2.0",
    )
    addendum = CatalogEntry(
        doc_id="oc-200",
        filename="OC 200.pdf",
        circular_number="NPCI/UPI/OC No. 200/2024-25",
        date="12 July 2024",
        subject="Single Block Multiple Debits",
        references=["OC 056"],
    )

    catalog.save_catalog([base, addendum])
    entries = {entry.doc_id: entry for entry in catalog.load_catalog()}
    tree = json.loads(catalog.corpus_tree_path.read_text(encoding="utf-8"))

    assert "Mandate & recurring payments" in entries["oc-200"].topics
    assert entries["oc-200"].related_doc_ids == ["oc-56"]
    assert entries["oc-56"].related_doc_ids == ["oc-200"]
    assert any(
        child["node_type"] == "topic_group"
        for year in tree["children"]
        for child in year["children"]
    )
    catalog_text = catalog.format_for_llm([entries["oc-200"]])
    assert "topics: Mandate & recurring payments" in catalog_text
    assert "related circulars: NPCI/UPI/OC No. 56/2018-19" in catalog_text


def test_topic_aliases_help_cpu_shortlisting(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    entries = [
        CatalogEntry(
            doc_id="mandate",
            filename="Circular 200.pdf",
            circular_number="OC 200",
            subject="Operational changes",
            doc_description="Single Block Multiple Debits for UPI mandate transactions.",
        )
    ]
    entries.extend(
        CatalogEntry(
            doc_id=f"unrelated-{index}",
            filename=f"Circular {index + 1}.pdf",
            circular_number=f"OC {index + 1}",
            subject=f"Unrelated subject {index}",
        )
        for index in range(20)
    )
    catalog.save_catalog(entries)

    shortlisted, confidence = catalog.shortlist("UPI AutoPay", limit=5)

    assert shortlisted[0].doc_id == "mandate"
    assert confidence > 0


def test_catalog_migrates_existing_year_tree(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    legacy_entry = CatalogEntry(
        doc_id="oc-226",
        filename="OC 226.pdf",
        circular_number="OC 226",
        subject="Additional authentication methods",
    )
    catalog.corpus_tree_path.write_text(
        json.dumps({
            "schema_version": 1,
            "children": [{
                "node_type": "year_group",
                "children": [{
                    "node_type": "document",
                    "metadata": legacy_entry.model_dump(),
                }],
            }],
        }),
        encoding="utf-8",
    )

    entries = catalog.load_catalog()

    assert entries[0].topics == ["Authentication & security"]
    assert json.loads(catalog.corpus_tree_path.read_text(encoding="utf-8"))["schema_version"] == 3


def test_catalog_skips_ambiguous_circular_references(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    source = CatalogEntry(
        doc_id="source",
        filename="OC 200.pdf",
        circular_number="OC 200",
        subject="Mandate amendment",
        references=["OC 56"],
    )
    duplicate_refs = [
        CatalogEntry(
            doc_id=f"target-{year}",
            filename=f"OC 56 {year}.pdf",
            circular_number=f"OC 56/{year}",
            subject="Earlier UPI circular",
        )
        for year in ("2018-19", "2020-21")
    ]

    catalog.save_catalog([source] + duplicate_refs)
    entries = {entry.doc_id: entry for entry in catalog.load_catalog()}

    assert entries["source"].related_doc_ids == []


def test_rupay_topics_use_product_specific_rules(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    rupay_transaction_topics = classify_topics(
        "Enablement of RuPay Credit Card on UPI for International Merchant Transactions",
        product="rupay",
    )
    rupay_topics = classify_topics(
        "RuPay Insurance Program for FY 2026-27 - PMJDY Cards",
        product="rupay",
    )
    upi_topics = classify_topics(
        "Introduction of new features for Credit Accounts",
        product="upi",
    )
    catalog.save_catalog([
        CatalogEntry(
            doc_id="rupay-insurance",
            filename="RuPay OC 051.pdf",
            product="rupay",
            subject="RuPay Insurance Program for PMJDY Cards",
        )
    ])
    entry = catalog.load_catalog()[0]

    assert "RuPay card products & variants" in rupay_transaction_topics
    assert "RuPay international & cross-border" in rupay_transaction_topics
    assert "RuPay merchant acceptance & terminals" in rupay_transaction_topics
    assert "RuPay on UPI & tokenization" in rupay_transaction_topics
    assert "RuPay insurance & cardholder benefits" in rupay_topics
    assert "Credit on UPI" not in rupay_topics
    assert "Credit on UPI" in upi_topics
    assert entry.product == "rupay"
    assert entry.topics == rupay_topics
    assert infer_product(r"C:\repo\circulars\rupay\current\OC 051.pdf") == "rupay"


def test_manifest_product_is_carried_to_index_task(tmp_path: Path):
    pdf = tmp_path / "circulars" / "rupay" / "current" / "RuPay OC 051.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-")
    manifest = tmp_path / "circulars" / "manifest.csv"
    manifest.write_text(
        "id,product,status,file\n"
        f"51,rupay,current,{pdf.relative_to(tmp_path)}\n",
        encoding="utf-8",
    )

    plan = plan_sync(PageIndexCatalog(tmp_path / "pageindex"), manifest)

    assert len(plan.tasks) == 1
    assert plan.tasks[0].product == "rupay"


def test_end_to_end_llm_tree_and_two_stage_retrieval(tmp_path: Path):
    sample_pdf = _sample_pdf()

    cfg = PipelineConfig(
        llm=LLMConfig(api_key="test-key", base_url="https://api.openai.com/v1", model_name="gpt-4o-mini"),
        input_dir=TEST_FILES_DIR,
        output_dir=tmp_path / "pageindex",
    )
    rag = CircularsRAGPipeline(config=cfg)

    # Index heuristically first to get doc_id, then re-index with MockLLMClient
    from pageindex_rag.pdf_extractor import make_doc_id
    doc_id = make_doc_id(sample_pdf)
    mock_llm = MockLLMClient(target_doc_id=doc_id)
    rag.llm = mock_llm
    rag.indexer.llm = mock_llm
    rag.retriever.llm = mock_llm
    rag.answerer.llm = mock_llm

    tree = rag.index_pdf(sample_pdf, force=True, use_llm=True)
    assert tree.indexing_mode == "llm"
    assert tree.metadata.circular_number == SAMPLE_CIRCULAR_NUMBER
    # Multi-pass indexing covers every page with LLM nodes, in order, with no
    # heuristic "Pages X-Y" fallback nodes.
    assert tree.structure[0].title == "Scheme Overview"
    assert not any(node.title.startswith("Pages ") for node in tree.structure)
    expected_start = 1
    for node in tree.structure:
        assert node.start_index == expected_start
        expected_start = node.end_index + 1
    assert expected_start == tree.metadata.page_count + 1

    result = rag.query("Which merchants does the UPI Vyapaar Saksham Scheme target?")
    assert SAMPLE_OC in result.answer
    assert len(result.citations) >= 1
    assert result.citations[0]["page_number"] == 1
    assert result.retrieval.selected_docs[0]["doc_id"] == doc_id
    assert result.retrieval.retrieved_nodes[0].node_id == "0001"
