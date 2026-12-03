"""Tests for links between a circular and its addenda (catalog.link_addenda) and for
reading linked circulars together at retrieval (retriever.add_linked)."""

from pathlib import Path
from typing import Any, Dict, List

from pageindex_rag.catalog import PageIndexCatalog, link_addenda, own_circular_key
from pageindex_rag.config import LLMConfig, PipelineConfig
from pageindex_rag.library import Route
from pageindex_rag.models import CatalogEntry, CircularMetadata, DocumentTree, PageContent, PageNode
from pageindex_rag.retriever import VectorlessRetriever, add_linked


def _entry(doc_id: str, number: str, subject: str, fy: str = "FY 2020-21", product: str = "upi",
           filename: str = "") -> CatalogEntry:
    return CatalogEntry(doc_id=doc_id, filename=filename or f"{doc_id}.pdf", product=product,
                        circular_number=number, financial_year=fy, subject=subject)


def test_an_addendum_and_its_circular_are_linked_newest_first():
    entries = [
        _entry("oc94", "NPCI/UPI/OC No. 94/2020-21", "Creation of Secondary / Back up UPI ID"),
        _entry("oc94a", "NPCI/UPI/OC No. 94A/2020-21", "Addendum to OC 94"),
        _entry("oc94b", "NPCI/UPI/OC No. 94B/2022-23", "Addendum to OC 94", fy="FY 2022-23"),
    ]
    links = link_addenda(entries)
    assert links["oc94"] == ["oc94b", "oc94a"]
    assert links["oc94a"] == ["oc94b", "oc94"]


def test_addenda_of_one_circular_are_linked_when_it_is_not_indexed():
    links = link_addenda([
        _entry("oc141b", "NPCI/UPI/OC-141 B/2022-23(Addendum)", "Addendum to OC-141 Safeguarding users on UPI"),
        _entry("oc141d", "NPCI/UPI/OC-141D/2024-25(Addendum)", "Addendum to OC-141 Safeguarding users on UPI"),
    ])
    assert links == {"oc141b": ["oc141d"], "oc141d": ["oc141b"]}


def test_circulars_that_only_share_a_number_are_not_linked():
    links = link_addenda([
        # Two circulars numbered 97, neither an addendum.
        _entry("imps97", "NPCI/IMPS and UPI/OC No.97/2020-21", "Two additional settlement cycles in IMPS and UPI"),
        _entry("upi97", "NPCI/UPI/OC-97/2020-21", "Volume cap for Third Party App Providers"),
        # A lettered number on an unrelated subject.
        _entry("oc39", "NPCI/UPI/OC No. 39/2017-18", "Efficient implementations for merchant on-boarding on UPI"),
        _entry("oc39a", "NPCI/UPI/OC No. 39A/2025-26", "Handling of Deemed Approval status for P2M transactions "
                                                       "where Acquiring PSP and Merchant Bank are the same"),
        # RuPay numbers restart each financial year.
        _entry("rupay38", "NPCI/RuPay/OC-38/FY 24-25", "Card tokenisation", fy="FY 2024-25", product="rupay"),
        _entry("rupay38a", "NPCI/RuPay/OC-38A/FY 25-26", "Addendum to NRP and PRD process", fy="FY 2025-26",
               product="rupay"),
    ])
    assert links == {}


def test_a_circular_naming_another_in_its_subject_is_linked_to_it():
    compliance = _entry("is001", "NPCI/2018-19/IS/001", "Compliance to Circular 15B and 32",
                        filename="Compliance to Circular 15B and 32_898.pdf")
    oc15b = _entry("oc15b", "NPCI/UPI/OC No. 15B/2017-18", "Single PSP model Merchant integration")
    # The file name names other circulars; it is not this one's own number.
    assert own_circular_key(compliance) == ""
    assert link_addenda([compliance, oc15b]) == {"is001": ["oc15b"], "oc15b": ["is001"]}


def test_a_number_written_0C_or_with_a_slash_is_read():
    entries = [
        _entry("oc76", "NPCI/UPI/2019-20/0C/76", "Revision in transaction limits based on merchant types"),
        _entry("oc76a", "NPCI/UPI/2023-24/OC/76A", "Revision in transaction limits based on merchant types"),
    ]
    assert [own_circular_key(e) for e in entries] == ["76", "76A"]
    assert link_addenda(entries) == {"oc76": ["oc76a"], "oc76a": ["oc76"]}


def _by_id(links: Dict[str, List[str]]) -> Dict[str, CatalogEntry]:
    return {doc_id: CatalogEntry(doc_id=doc_id, filename=f"{doc_id}.pdf", linked_doc_ids=linked)
            for doc_id, linked in links.items()}


def test_linked_circulars_follow_the_one_that_brought_them():
    by_id = _by_id({"a": ["a1", "a2", "a3"], "b": [], "c": ["a2"], "a1": [], "a2": [], "a3": []})

    doc_ids, linked_from = add_linked(["a", "b", "c"], by_id, per_doc=2, limit=6)

    assert doc_ids == ["a", "a1", "a2", "b", "c"]
    assert linked_from == {"a1": "a", "a2": "a"}


def test_a_chosen_circular_moves_up_next_to_its_link_and_the_limit_drops_added_ones():
    by_id = _by_id({"a": ["d", "x"], "b": ["y"], "c": [], "d": [], "x": [], "y": []})

    doc_ids, linked_from = add_linked(["a", "b", "c", "d"], by_id, per_doc=2, limit=5)

    # d was chosen fourth; it moves up next to a and stays a chosen circular.
    assert doc_ids == ["a", "d", "x", "b", "c"]
    assert linked_from == {"x": "a"}


class _TreeSearchLLM:
    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        return {"thinking": "", "node_list": [{"node_id": "0001", "reason": "rules"}]}


def test_retrieval_reads_the_circular_an_addendum_amends(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    for doc_id, number, subject in (
        ("oc94", "NPCI/UPI/OC No. 94/2020-21", "Creation of Secondary / Back up UPI ID"),
        ("oc94a", "NPCI/UPI/OC No. 94A/2020-21", "Addendum to OC 94"),
    ):
        meta = CircularMetadata(doc_id=doc_id, filename=f"{doc_id}.pdf", product="upi", circular_number=number,
                                date="1 July 2020", subject=subject, page_count=1)
        node = PageNode(node_id="0001", title="Rules", start_index=1, end_index=1, summary=subject)
        catalog.save_document_tree(DocumentTree(metadata=meta, structure=[node],
                                                pages=[PageContent(page_number=1, text=subject)]))
    config = PipelineConfig(llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m"),
                            output_dir=tmp_path / "pageindex")
    retriever = VectorlessRetriever(config, _TreeSearchLLM(), catalog)
    retriever.navigator.route = lambda question: Route()
    retriever.navigator.choose_circulars = lambda question, route, max_docs, *rest: (["oc94a"], [])

    result = retriever.retrieve("When may a secondary UPI ID be used?")

    assert [(d["doc_id"], d["reason"]) for d in result.selected_docs] == [
        ("oc94a", "chosen from its topic guide"),
        ("oc94", "linked by number to NPCI/UPI/OC No. 94A/2020-21"),
    ]
    assert result.reasoning_trace["navigation"]["linked_doc_ids"] == ["oc94"]
