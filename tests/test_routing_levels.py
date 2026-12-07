"""Tests for the routing levels added after topic guides: yearly series, subtopics,
section titles for page ranges, and the term index."""

import re
from pathlib import Path
from typing import Any, Dict, List

from pageindex_rag.common import financial_year as fy
from pageindex_rag.catalog import PageIndexCatalog, link_series
from pageindex_rag.config import LLMConfig, PipelineConfig
from pageindex_rag.library import LibraryNavigator, read_choices, read_circulars, topic_slug
from pageindex_rag.models import CatalogEntry, CircularMetadata, DocumentTree, PageContent, PageNode
from pageindex_rag.retrieval import VectorlessRetriever, drop_copies, pick_series_year
from pageindex_rag.catalog import TermIndex, index_words, load_term_index
from pageindex_rag.library import classify_subtopics
from pageindex_rag.ingestion.tree_indexer import PageIndexTreeBuilder
from pageindex_rag.ingestion.summaries import page_range_nodes

INSURANCE = "RuPay insurance & cardholder benefits"


def _config(tmp_path: Path) -> PipelineConfig:
    config = PipelineConfig(llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m"),
                            output_dir=tmp_path / "pageindex")
    config.llm.context_tokens = 8192
    return config


def _entry(doc_id: str, subject: str, fy_label: str, product: str = "rupay", filename: str = "",
           number: str = "N/A") -> CatalogEntry:
    return CatalogEntry(doc_id=doc_id, filename=filename or f"{doc_id}.pdf", product=product,
                        circular_number=number, financial_year=fy_label, subject=subject)


# ---------------------------------------------------------------- yearly series


def test_yearly_annexures_form_one_series_per_variant():
    entries = [
        _entry("faq25", "Frequently Asked Questions for RuPay Insurance Program 2025-26 for RuPay Platinum "
                        "and Select Cards", "FY 2025-26",
               filename="Annexure-B-Frequently Asked Questions for Platinum and Select Cards FY2025-26_3665.pdf"),
        _entry("faq24", "Frequently Asked Questions regarding RuPay Insurance Program for FY 2024-25", "FY 2024-25",
               filename="Annexure B - Frequently Asked Questions 2024-25 - Premium_551.pdf"),
        _entry("faq23", "RuPay Insurance Program 2023-24 Frequently Asked Questions (Annexure B)", "FY 2023-24",
               filename="Annexure B - Frequently Asked Questions 2023-24 - Premium_578.pdf"),
        _entry("pmjdy25", "Annexure B: Frequently Asked Questions for RuPay Insurance Program for PMJDY Cards",
               "FY 2025-26", filename="Annexure-B-Frequently Asked Questions for PMJDY Cards FY2025-26_3660.pdf"),
        _entry("pmjdy23", "RuPay Insurance Program - RuPay PMJDY Cards for FY - 2023-24 Frequently Asked Questions",
               "FY 2023-24", filename="Annexure B - Frequently Asked Questions FY 2023-24 PMJDY_583.pdf"),
        # The claim form is another annexure (C), so another series.
        _entry("claim24", "Personal Accident Insurance Claim Form for RuPay Cardholders", "FY 2024-25",
               filename="Annexure C - Claim Form 2024-25 - Premium_552.pdf"),
    ]
    series = link_series(entries)
    assert series["faq23"] == ["faq25", "faq24"]
    assert series["pmjdy23"] == ["pmjdy25"]
    assert "claim24" not in series


def test_addenda_and_titles_without_a_year_are_not_series():
    entries = [
        _entry("oc184", "Modification in UPI chargeback rules and procedures", "FY 2023-24", "upi"),
        _entry("oc184a", "Addendum to OC-184 Modification in UPI chargeback rules and procedures", "FY 2024-25",
               "upi"),
        _entry("autopay1", "Enhancement of UPI Autopay", "FY 2025-26", "upi"),
        _entry("autopay2", "Enhancement of Limits for UPI AutoPay", "FY 2023-24", "upi"),
    ]
    assert link_series(entries) == {}


def _by_id(*entries: CatalogEntry) -> Dict[str, CatalogEntry]:
    series = link_series(list(entries))
    return {e.doc_id: e.model_copy(update={"series_doc_ids": series.get(e.doc_id, [])}) for e in entries}


SERIES = (
    _entry("p25", "RuPay Insurance Program FY 2025-26- RuPay PMJDY Cards", "FY 2025-26"),
    _entry("p22", "RuPay Insurance Program FY 2022-23 — RuPay PMJDY Cards", "FY 2021-22"),
    _entry("p21", "RuPay Insurance Program FY 2021-22 — RuPay PMJDY Cards", "FY 2020-21"),
    _entry("lounge", "RuPay Platinum Debit Card Lounge Program", "FY 2024-25"),
)


def test_the_years_chosen_are_kept_when_the_question_names_none():
    assert pick_series_year(["p21", "lounge", "p22"], _by_id(*SERIES), set()) == (["p21", "lounge", "p22"], {})


def test_the_year_the_question_names_is_read():
    years = fy.named_in("What did the PMJDY insurance program cover in FY 2020-21?")
    assert years == {"FY 2020-21"}
    doc_ids, replaced = pick_series_year(["p25", "lounge", "p22"], _by_id(*SERIES), years)
    # Both chosen years become the one named, read once; the slot of the other is free.
    assert doc_ids == ["p21", "lounge"]
    assert replaced == {"p21": "p25"}


def test_a_second_copy_of_a_circular_is_dropped():
    one = _entry("oc234", "Safeguarding User Information in UPI", "FY 2026-27", "upi",
                 number="NPCI/UPI/OC-234/2026-27")
    copy = one.model_copy(update={"doc_id": "oc234copy"})
    other = _entry("annex", "Claim form", "FY 2026-27", "rupay")
    annex_copy = other.model_copy(update={"doc_id": "annexcopy"})  # no number of its own: kept
    by_id = {e.doc_id: e for e in (one, copy, other, annex_copy)}
    assert drop_copies(["oc234", "annex", "oc234copy", "annexcopy"], by_id) == ["oc234", "annex", "annexcopy"]


# ---------------------------------------------------------------- subtopics


def test_subtopics_by_keywords_and_the_last_takes_the_rest():
    assert classify_subtopics(INSURANCE, "Annexure B - Frequently Asked Questions 2024-25") == [
        "Insurance FAQs and benefit tables (Annexure B)"]
    assert classify_subtopics(INSURANCE, "Something else entirely") == ["Other insurance and benefit circulars"]
    assert classify_subtopics("Credit on UPI", "anything") == []


def _insurance_catalog(tmp_path: Path) -> PageIndexCatalog:
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([
        CatalogEntry(doc_id="faq", filename="Annexure B - Frequently Asked Questions 2024-25.pdf", product="rupay",
                     circular_number="N/A", subject="Frequently Asked Questions 2024-25",
                     routed_topics=[INSURANCE]),
        CatalogEntry(doc_id="lounge", filename="lounge.pdf", product="rupay", circular_number="NPCI/2024-25/RuPay/005",
                     date="31 May 2024", subject="RuPay Platinum Debit Card Lounge Program", routed_topics=[INSURANCE]),
    ])
    return catalog


def test_a_split_topic_lists_subtopics_and_each_subtopic_its_circulars(tmp_path: Path):
    catalog = _insurance_catalog(tmp_path)
    topic_dir = catalog.library_dir / "rupay" / topic_slug(INSURANCE)
    assert [title for _, title, _ in read_choices(topic_dir / "agents.md")] == [
        "Insurance FAQs and benefit tables (Annexure B)", "Lounge access and other card benefits"]
    assert read_circulars(topic_dir / topic_slug("Lounge access and other card benefits") / "agents.md") == {
        1: "lounge"}


class _NavLLM:
    """Chooses sub-folders by title, circulars by doc_id, and gives fixed index terms."""

    def __init__(self, folders: Dict[str, List[str]], circulars: List[str] = (), terms: List[str] = ()):
        self.folders, self.circulars, self.terms = folders, list(circulars), list(terms)
        self.prompts: List[str] = []

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        system, user = messages[0]["content"], messages[1]["content"]
        self.prompts.append(user)
        if "back-of-book index" in system:
            return {"terms": self.terms}
        if "navigate a library" in system or "file a new circular" in system:
            guide = re.search(r"Guide \(([^)]+)\)", user).group(1)
            numbers = {title: int(n) for n, title in re.findall(r"^### (\d+)\. \[(.+?)\]", user, re.MULTILINE)}
            return {"choices": [numbers[t] for t in self.folders.get(guide, []) if t in numbers]}
        if "choose which NPCI" in system:
            listed = {doc_id: int(n) for n, doc_id in re.findall(r"^(\d+)\. .*\(`([^`]+)`\)", user, re.MULTILINE)}
            return {"choices": [listed[d] for d in self.circulars if d in listed]}
        return {"thinking": "", "node_list": [{"node_id": "0001", "reason": "rules"}]}


def test_a_question_goes_down_into_subtopics(tmp_path: Path):
    catalog = _insurance_catalog(tmp_path)
    folder = topic_slug(INSURANCE)
    llm = _NavLLM({"rupay/agents.md": [INSURANCE],
                   f"rupay/{folder}/agents.md": ["Lounge access and other card benefits"]})
    navigator = LibraryNavigator(_config(tmp_path), llm, catalog.library_dir)

    route = navigator.route("How many RuPay lounge visits are free?")

    assert route.topics == [("rupay", f"{INSURANCE} > Lounge access and other card benefits",
                             f"{folder}/lounge-access-and-other-card-benefits")]
    assert navigator.place_subtopics("rupay", [INSURANCE], "N/A", "Lounge rules", "") == [
        "Lounge access and other card benefits"]


# ---------------------------------------------------------------- section titles


def _paged_tree() -> DocumentTree:
    child = PageNode(node_id="0001.1", title="FAQs - Annexure B (pp. 6-7)", start_index=6, end_index=7,
                     summary="RuPay Insurance Program 2022-23 Frequently Asked Questions Annexure B 6 of 11")
    root = PageNode(node_id="0001", title="FAQs - Annexure B", start_index=1, end_index=7, nodes=[child])
    meta = CircularMetadata(doc_id="faq", filename="faq.pdf", product="rupay", subject="Insurance FAQs")
    pages = [PageContent(page_number=n, text=f"page {n}: loss of one limb 50%") for n in range(1, 8)]
    return DocumentTree(metadata=meta, structure=[root], pages=pages)


class _TitleLLM:
    def __init__(self, reply: Dict[str, str]):
        self.reply = reply
        self.texts: List[str] = []

    def chat_json(self, messages, **kwargs):
        self.texts.append(messages[1]["content"])
        return self.reply


def test_sections_named_only_by_page_range_get_titles_from_their_pages(tmp_path: Path):
    tree = _paged_tree()
    assert [node.node_id for node, _ in page_range_nodes(tree.structure)] == ["0001.1"]
    llm = _TitleLLM({"title": "Benefit table: permanent disablement (pp. 6-7)",
                     "summary": "Percent of sum insured for loss of limbs, eyes and hearing."})
    builder = PageIndexTreeBuilder(_config(tmp_path), llm)

    assert builder.retitle_page_ranges(tree) == 1

    node = tree.find_node("0001.1")
    assert node.title == "Benefit table: permanent disablement"  # no page range, so not retitled again
    assert node.summary.startswith("Percent of sum insured")
    assert "[page 6]" in llm.texts[0] and "[page 5]" not in llm.texts[0]
    assert page_range_nodes(tree.structure) == []


def test_a_section_keeps_its_title_when_the_llm_gives_none(tmp_path: Path):
    tree = _paged_tree()
    assert PageIndexTreeBuilder(_config(tmp_path), _TitleLLM({"title": ""})).retitle_page_ranges(tree) == 0
    assert tree.find_node("0001.1").title == "FAQs - Annexure B (pp. 6-7)"


# ---------------------------------------------------------------- term index


def _tree(doc_id: str, product: str, subject: str, sections: Dict[str, str]) -> DocumentTree:
    nodes = [PageNode(node_id=f"000{n}", title=title, start_index=1, end_index=1, summary=summary)
             for n, (title, summary) in enumerate(sections.items(), start=1)]
    meta = CircularMetadata(doc_id=doc_id, filename=f"{doc_id}.pdf", product=product, subject=subject,
                            circular_number=f"NPCI/UPI/OC No. {len(doc_id)}/2018-19", date="1 May 2018")
    return DocumentTree(metadata=meta, structure=nodes, pages=[PageContent(page_number=1, text=subject)])


OC57 = _tree("oc57", "upi", "Changes in PSP & Customer communication to prevent fraudulent transactions", {
    "Account Number Masking Protocol": "PSPs must display only the last four digits of the account number.",
    "Standardized SMS Format for Collect Request": "The SMS format for collect requests.",
})
LIMITS = _tree("limits", "upi", "Revision in transaction limits", {
    "Limits by category": "Per transaction limit for each merchant category.",
})


def test_index_words_are_stemmed_and_skip_general_words():
    assert index_words("Masking of the UPI account numbers") == ["mask", "account", "number"]


def test_a_term_finds_sections_holding_all_its_words():
    index = TermIndex.build([OC57, LIMITS])
    hits = index.lookup(["account number masking", "collect request"])
    assert [(h.doc_id, h.terms) for h in hits] == [("oc57", ["account number masking", "collect request"])]
    assert hits[0].sections == ["Account Number Masking Protocol", "Standardized SMS Format for Collect Request"]
    assert index.lookup(["masking"], allowed={"limits"}) == []


def test_the_saved_index_is_rebuilt_when_a_tree_changes(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_document_tree(LIMITS.model_copy(deep=True))
    entries = catalog.load_catalog()
    first = load_term_index(catalog.output_dir, catalog.trees_dir, entries)
    assert first.lookup(["masking"]) == []

    catalog.save_document_tree(OC57.model_copy(deep=True))
    entries = catalog.load_catalog()
    assert [h.doc_id for h in load_term_index(catalog.output_dir, catalog.trees_dir, entries).lookup(["masking"])] \
        == ["oc57"]


def test_retrieval_reads_a_circular_found_in_the_term_index(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    for tree in (OC57, LIMITS):
        catalog.save_document_tree(tree.model_copy(deep=True), routed_topics=["Limits & transaction categories"]
                                   if tree is LIMITS else ["Authentication & security"])
    # The question is routed to the limits topic, which does not list OC 57.
    llm = _NavLLM({"upi/agents.md": ["Limits & transaction categories"]}, circulars=["oc57"],
                  terms=["account number masking", "UPI"])
    retriever = VectorlessRetriever(_config(tmp_path), llm, catalog)

    result = retriever.retrieve("How many digits of the account number may UPI apps show?")

    assert [(d["doc_id"], d["reason"]) for d in result.selected_docs] == [
        ("oc57", "term index: account number masking")]
    navigation = result.reasoning_trace["navigation"]
    assert navigation["index_terms"] == ["account number masking", "UPI"]
    assert navigation["index_doc_ids"] == ["oc57"]
    listing = next(p for p in llm.prompts if "Index of section titles" in p)
    assert '"Account Number Masking Protocol"' in listing
