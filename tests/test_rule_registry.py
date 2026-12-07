"""Evidence-backed amendment and supersession registry tests."""

import pytest
import csv
from pathlib import Path
from types import SimpleNamespace

from pageindex_rag.answering import GroundedAnswerer
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.config import PipelineConfig
from pageindex_rag.models import (
    CatalogEntry,
    CircularMetadata,
    DocumentTree,
    PageContent,
    RetrievalResult,
)
from pageindex_rag.retrieval import VectorlessRetriever
from pageindex_rag.ingestion.pdf_extractor import make_doc_id
from pageindex_rag.catalog import RuleRegistry, extract_relationship_candidates


def test_verified_relationship_requires_source_and_evidence_page(tmp_path):
    registry = RuleRegistry(tmp_path / "rule_registry.json")
    with pytest.raises(ValueError, match="evidence_source and evidence_page"):
        registry.upsert_relationship("A", "amended_by", "B")


def test_explicit_relationship_chain_expands_in_current_direction(tmp_path):
    registry = RuleRegistry(tmp_path / "rule_registry.json")
    registry.upsert_relationship(
        "A", "amended_by", "B", evidence_source="Circular B", evidence_page=1,
        scope="Transaction limit",
    )
    registry.upsert_relationship(
        "C", "supersedes", "B", evidence_source="Circular C", evidence_page=2,
        scope="Entire Circular B",
    )

    expanded, origins = registry.expand_verified(["A"], limit=4)
    context = registry.context_for(expanded)

    assert expanded == ["A", "B", "C"]
    assert origins == {"B": "A", "C": "B"}
    assert len(context["relationships"]) == 2
    assert context["statuses"] == {}


def test_unverified_relationship_is_not_used_for_candidate_expansion(tmp_path):
    registry = RuleRegistry(tmp_path / "rule_registry.json")
    registry.upsert_relationship(
        "A", "superseded_by", "B", verification_status="provisional",
        evidence_source="Needs review",
    )

    expanded, origins = registry.expand_verified(["A"], limit=4)
    context = registry.context_for(expanded)

    assert expanded == ["A"]
    assert origins == {}
    assert context["relationships"][0]["verification_status"] == "provisional"
    assert context["unverified_selected"] == ["A"]


def test_date_alone_does_not_create_relationships(tmp_path):
    registry = RuleRegistry(tmp_path / "rule_registry.json")
    registry.set_status(
        "A", "active", effective_date="2026-01-01",
        evidence_source="catalog metadata", evidence_page=1,
    )

    assert registry.get_status("A")["status"] == "active"
    assert registry.relationships_for(["A"]) == []
    assert registry.expand_verified(["A"], limit=4) == (["A"], {})


def test_current_rule_answer_receives_relationship_scope_and_evidence(tmp_path):
    registry = RuleRegistry(tmp_path / "rule_registry.json")
    registry.upsert_relationship(
        "A", "amended_by", "B", evidence_source="Circular B", evidence_filename="B.pdf",
        evidence_page=1, scope="Transaction limit",
    )
    registry.upsert_relationship(
        "C", "supersedes", "B", evidence_source="Circular C", evidence_filename="C.pdf",
        evidence_page=2, scope="Entire Circular B",
    )

    class CapturingLLM:
        def __init__(self):
            self.messages = None

        def chat(self, messages, **kwargs):
            self.messages = messages
            return "The verified current requirement is stated in Circular C [Circular C, p. 2]."

    llm = CapturingLLM()
    retrieval = RetrievalResult(
        query="What is the current limit?",
        pages_context=[{
            "doc_id": "C", "filename": "C.pdf", "circular_number": "Circular C",
            "date": "2026-01-01", "page_number": 2, "text": "The requirement is ...",
        }],
        reasoning_trace={
            "query_intent": {"kind": "current_rule"},
            "rule_registry": registry.context_for(["A", "B", "C"]),
        },
    )

    GroundedAnswerer(PipelineConfig(), llm).answer("What is the current limit?", retrieval)

    system_prompt, user_prompt = [message["content"] for message in llm.messages]
    assert "A amended_by B" in user_prompt
    assert "scope=Transaction limit" in user_prompt
    assert "C supersedes B" in user_prompt
    assert "evidence=Circular C C.pdf page=2" in user_prompt
    assert "A later date alone does not establish" in system_prompt


def test_retrieval_adds_verified_related_circular_and_records_it(tmp_path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([
        CatalogEntry(doc_id="A", filename="A.pdf", product="upi", circular_number="OC 10",
                     subject="Base requirement"),
        CatalogEntry(doc_id="B", filename="B.pdf", product="upi", circular_number="OC 20",
                     subject="Separate subject"),
    ])
    catalog.rule_registry.upsert_relationship(
        "A", "amended_by", "B", evidence_source="Circular B", evidence_filename="B.pdf",
        evidence_page=1, scope="Transaction limit",
    )

    class UnusedLLM:
        pass

    retriever = VectorlessRetriever(PipelineConfig(output_dir=tmp_path / "pageindex"), UnusedLLM(), catalog)
    retriever.navigator.route = lambda query: SimpleNamespace(products=["upi"], topics=[], steps=[])
    retriever.navigator.index_terms = lambda query: []
    retriever.navigator.choose_circulars = lambda query, route, max_docs, index_listing: (["A"], [])
    retriever._search_selected = lambda query, docs, entries_by_id=None: ([], {})

    result = retriever.retrieve("What is the current limit under OC 10?")

    assert [doc["doc_id"] for doc in result.selected_docs] == ["A", "B"]
    assert result.selected_docs[1]["reason"] == "verified rule relationship to OC 10"
    assert result.reasoning_trace["navigation"]["verified_rule_doc_ids"] == ["B"]
    assert result.reasoning_trace["query_intent"]["kind"] == "current_rule"
    assert result.reasoning_trace["rule_registry"]["relationships"][0]["scope"] == "Transaction limit"


def test_manifest_status_sync_records_categories_without_creating_relations(tmp_path):
    catalog = PageIndexCatalog(tmp_path / "outputs" / "pageindex")
    manifest = tmp_path / "circulars" / "manifest.csv"
    manifest.parent.mkdir(parents=True)
    rows = [
        {"id": "1", "status": "current", "file": r"circulars\upi\current\OC 1.pdf"},
        {"id": "2", "status": "consolidated", "file": r"circulars\upi\consolidated\OC 2.pdf"},
        {"id": "3", "status": "withdrawn", "file": r"circulars\upi\withdrawn\OC 3.pdf"},
    ]
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "status", "file"])
        writer.writeheader()
        writer.writerows(rows)

    assert catalog.sync_rule_statuses_from_manifest(manifest) == 3
    assert catalog.sync_rule_statuses_from_manifest(manifest) == 0
    statuses = [
        catalog.rule_registry.get_status(make_doc_id(Path(row["file"])))
        for row in rows
    ]
    assert [status["status"] for status in statuses] == ["active", "consolidated", "withdrawn"]
    assert all(status["verification_status"] == "verified" for status in statuses)
    assert all(status["evidence_page"] is None for status in statuses)
    assert catalog.rule_registry.relationships_for([status["circular_id"] for status in statuses]) == []


def test_extract_provisional_relationships_and_preserve_verified(tmp_path):
    registry = RuleRegistry(tmp_path / "rule_registry.json")
    entries = {
        "oc-10": CatalogEntry(doc_id="oc-10", filename="OC 10.pdf", product="upi", circular_number="NPCI/UPI/OC No. 10/2023-24"),
        "oc-10a": CatalogEntry(doc_id="oc-10a", filename="OC 10A.pdf", product="upi", circular_number="NPCI/UPI/OC No. 10A/2024-25"),
        "oc-20": CatalogEntry(doc_id="oc-20", filename="OC 20.pdf", product="upi", circular_number="NPCI/UPI/OC No. 20/2025-26"),
    }
    trees = [
        DocumentTree(
            metadata=CircularMetadata(doc_id="oc-10a", filename="OC 10A.pdf", product="upi",
                                      circular_number="NPCI/UPI/OC No. 10A/2024-25", date="10 June 2024",
                                      subject="Addendum to OC 10"),
            pages=[PageContent(page_number=1, text="This is an addendum to NPCI/UPI/OC No. 10/2023-24.")],
        ),
        DocumentTree(
            metadata=CircularMetadata(doc_id="oc-20", filename="OC 20.pdf", product="upi",
                                      circular_number="NPCI/UPI/OC No. 20/2025-26", date="01 May 2025",
                                      subject="Revised Guidelines"),
            pages=[PageContent(page_number=1, text="Issued in supersession of OC 10.")],
        ),
    ]

    candidates = extract_relationship_candidates(trees, entries)
    assert {(c["source_id"], c["relation_type"], c["related_id"]) for c in candidates} == {
        ("oc-10a", "amends", "oc-10"),
        ("oc-20", "supersedes", "oc-10"),
    }
    assert all(c["verification_status"] == "provisional" and c["evidence_page"] == 1 for c in candidates)

    registry.upsert_relationship(
        "oc-10a", "amends", "oc-10", scope="Verified scope",
        evidence_source="NPCI/UPI/OC No. 10A/2024-25", evidence_page=1,
    )
    assert registry.sync_provisional_relationships(candidates) == 1
    assert registry.sync_provisional_relationships(candidates) == 0

    rels = {
        (r["source_id"], r["relation_type"], r["related_id"]): r
        for r in registry.relationships_for(["oc-10"])
    }
    assert rels[("oc-10a", "amends", "oc-10")]["verification_status"] == "verified"
    assert rels[("oc-10a", "amends", "oc-10")]["scope"] == "Verified scope"
    assert rels[("oc-20", "supersedes", "oc-10")]["verification_status"] == "provisional"
