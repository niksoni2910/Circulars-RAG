"""Tests for the topic-first agents.md library (library.py) and retrieval through it."""

import re
from pathlib import Path
from typing import Any, Dict, List

from batch_index import add_topics
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.config import LLMConfig, PipelineConfig
from pageindex_rag.library import (
    DEFAULT_PRODUCT_RULES,
    DEFAULT_ROOT_RULES,
    NO_RULES,
    RULES_END,
    RULES_START,
    LibraryNavigator,
    Route,
    guide_for_prompt,
    one_line_summary,
    parse_numbers,
    products_named,
    read_choices,
    read_circulars,
    read_rules,
    topic_guide_parts,
)
from pageindex_rag.models import CatalogEntry, CircularMetadata, DocumentTree, PageContent, PageNode
from pageindex_rag.retrieval import VectorlessRetriever


def _tree(doc_id: str, product: str, number: str, subject: str) -> DocumentTree:
    nodes = [PageNode(node_id="0001", title="Rules", start_index=1, end_index=1, summary=f"About {subject}")]
    meta = CircularMetadata(doc_id=doc_id, filename=f"{doc_id}.pdf", product=product, circular_number=number,
                            date="5 May 2025", subject=subject, page_count=1,
                            doc_description=f"{subject}: what members must do.")
    return DocumentTree(metadata=meta, structure=nodes, pages=[PageContent(page_number=1, text=f"{doc_id} text")])


TREES = [
    _tree("lite", "upi", "NPCI/UPI/OC No. 200/2025-26", "UPI Lite limit enhancement"),
    _tree("lite-old", "upi", "NPCI/UPI/OC No. 150/2025-26", "UPI Lite launch on feature phones"),
    _tree("mandate", "upi", "NPCI/UPI/OC No. 210/2025-26", "UPI AutoPay mandate changes"),
    _tree("qr", "upi", "NPCI/UPI/OC No. 220/2025-26", "Merchant QR code acceptance"),
    _tree("rupay-autopay", "rupay", "NPCI/RuPay/OC-15/FY 22-23", "RuPay AutoPay AFA limit enhancement"),
    _tree("rupay-insurance", "rupay", "NPCI/2025-26/RuPay/040", "RuPay insurance program"),
]


class _StubLLM:
    """Chooses guide entries by title and circulars by doc_id; tree search picks node 0001."""

    def __init__(self, folders: Dict[str, List[str]], circulars: List[str] = ()):
        self.folders = folders  # guide path -> titles to choose
        self.circulars = list(circulars)  # doc_ids to choose wherever listed
        self.guides: List[str] = []
        self.circular_prompts: List[str] = []

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        system, user = messages[0]["content"], messages[1]["content"]
        if "navigate a library" in system or "file a new circular" in system:
            guide = re.search(r"Guide \(([^)]+)\)", user).group(1)
            self.guides.append(guide)
            numbers = {title: int(n) for n, title in re.findall(r"^### (\d+)\. \[(.+?)\]", user, re.MULTILINE)}
            return {"choices": [numbers[t] for t in self.folders.get(guide, []) if t in numbers], "reason": "stub"}
        if "choose which NPCI" in system:
            self.circular_prompts.append(user)
            listed = {doc_id: int(n) for n, doc_id in re.findall(r"^(\d+)\. .*\(`([^`]+)`\)", user, re.MULTILINE)}
            if "Circulars chosen from the topic guides" in user:  # final choice: reverse the order shown
                return {"choices": sorted(listed.values(), reverse=True)}
            return {"choices": [listed[d] for d in self.circulars if d in listed], "reason": "stub"}
        return {"thinking": "", "node_list": [{"node_id": "0001", "reason": "rules"}]}


def _catalog(tmp_path: Path) -> PageIndexCatalog:
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    for tree in TREES:
        catalog.save_document_tree(tree.model_copy(deep=True))
    return catalog


def _config(tmp_path: Path) -> PipelineConfig:
    config = PipelineConfig(llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m"),
                            output_dir=tmp_path / "pageindex")
    config.llm.context_tokens = 8192
    return config


def _retriever(tmp_path: Path, llm: _StubLLM) -> VectorlessRetriever:
    return VectorlessRetriever(_config(tmp_path), llm, _catalog(tmp_path))


LITE = "UPI Lite, Circle & 123Pay"


# --- writing the guides ---------------------------------------------------------------

def test_guides_are_written_topic_first(tmp_path: Path):
    library = _catalog(tmp_path).library_dir

    assert [title for _, title, _ in read_choices(library / "agents.md")] == ["UPI", "RuPay"]
    upi_topics = [title for _, title, _ in read_choices(library / "upi" / "agents.md")]
    assert LITE in upi_topics and "Mandate & recurring payments" in upi_topics
    guide = library / "upi" / "upi-lite-circle-123pay" / "agents.md"
    topic = guide.read_text(encoding="utf-8")
    assert "### Circulars of FY 2025-26" in topic
    assert ("1. NPCI/UPI/OC No. 150/2025-26 | 5 May 2025 | UPI Lite launch on feature phones. "
            "UPI Lite launch on feature phones: what members must do. (`lite-old`)") in topic
    assert read_circulars(guide) == {1: "lite-old", 2: "lite"}
    assert read_rules(library / "agents.md") == DEFAULT_ROOT_RULES
    assert read_rules(library / "upi" / "agents.md") == DEFAULT_PRODUCT_RULES["upi"]
    assert read_rules(guide) == NO_RULES


def test_placing_again_only_adds_topics():
    assert add_topics(["Routing & availability", "General UPI"], ["Limits & transaction categories",
                                                                "Routing & availability"]) == [
        "Routing & availability", "General UPI", "Limits & transaction categories"]
    assert add_topics([], ["General UPI"]) == ["General UPI"]


def test_the_summary_line_keeps_facts_at_the_end_of_the_description():
    entry = CatalogEntry(
        doc_id="oc-141b", filename="oc-141b.pdf", subject="Addendum to OC-141 Safeguarding users on UPI",
        doc_description=("This addendum extends the scope of safeguarding UPI users by introducing specific "
                         "controls for merchants dealing in digital goods like gold and silver. It mandates "
                         "that UPI collect requests for these transactions will not be allowed from Android "
                         "users starting November 10, 2022."),
    )
    assert one_line_summary(entry).endswith("starting November 10, 2022.")


def test_a_guide_with_no_rules_gets_its_default_rules(tmp_path: Path):
    catalog = _catalog(tmp_path)
    guide = catalog.library_dir / "rupay" / "agents.md"
    text = guide.read_text(encoding="utf-8")
    start, end = text.index(RULES_START) + len(RULES_START), text.index(RULES_END)
    guide.write_text(text[:start] + f"\n{NO_RULES}\n" + text[end:], encoding="utf-8")

    catalog.save_document_tree(_tree("rupay-new", "rupay", "NPCI/2025-26/RuPay/041", "RuPay fuel surcharge fee"))

    assert read_rules(guide) == DEFAULT_PRODUCT_RULES["rupay"]


def test_hand_written_rules_survive_regeneration(tmp_path: Path):
    catalog = _catalog(tmp_path)
    guide = catalog.library_dir / "rupay" / "agents.md"
    text = guide.read_text(encoding="utf-8")
    rule = "- Pre-debit notification questions go to RuPay card products & variants."
    start, end = text.index(RULES_START) + len(RULES_START), text.index(RULES_END)
    guide.write_text(text[:start] + "\n" + rule + "\n" + text[end:], encoding="utf-8")

    catalog.save_document_tree(_tree("rupay-new", "rupay", "NPCI/2025-26/RuPay/041", "RuPay fuel surcharge fee"))

    assert read_rules(guide) == rule
    assert "RuPay fees, interchange & surcharges" in guide.read_text(encoding="utf-8")


def test_entries_without_a_number_are_listed_by_file_name(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([CatalogEntry(doc_id="claim", filename="Claim form.pdf", product="rupay",
                                       circular_number="N/A", subject="Claim form for insurance")])
    topic = (catalog.library_dir / "rupay" / "rupay-insurance-cardholder-benefits"
             / "insurance-claim-and-declaration-forms-annexures-c-and-d" / "agents.md")
    assert "1. Claim form.pdf | no date | Claim form for insurance (`claim`)" in topic.read_text(encoding="utf-8")


# --- reading the guides -------------------------------------------------------------

def test_guide_for_prompt_drops_examples_first(tmp_path: Path):
    library = _catalog(tmp_path).library_dir
    full = guide_for_prompt(library / "upi" / "agents.md", 100_000)
    assert "Recent:" in full and "<!--" not in full and NO_RULES not in full
    short = guide_for_prompt(library / "upi" / "agents.md", len(full) - 10)
    assert "Recent:" not in short and "### 1. [" in short


def test_a_long_topic_guide_is_read_in_parts_that_keep_the_rules(tmp_path: Path):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_catalog([
        CatalogEntry(doc_id=f"oc-{i}", filename=f"oc-{i}.pdf", product="upi",
                     circular_number=f"NPCI/UPI/OC No. {i}/2024-25", subject=f"UPI AutoPay mandate change {i}")
        for i in range(1, 61)
    ])
    guide = catalog.library_dir / "upi" / "mandate-recurring-payments" / "agents.md"
    guide.write_text(guide.read_text(encoding="utf-8").replace(NO_RULES, "- Prefer the newest."),
                     encoding="utf-8")

    parts = topic_guide_parts(guide, 2_000)

    assert len(parts) > 1 and all(len(part) <= 2_300 for part in parts)
    assert all("- Prefer the newest." in part and "### Circulars of FY 2024-25" in part for part in parts)
    listed = [int(n) for part in parts for n in re.findall(r"^(\d+)\. ", part, re.MULTILINE)]
    assert listed == list(range(1, 61))


def test_parse_numbers_accepts_numbers_and_names():
    assert parse_numbers({"choices": [2, "1"]}, {1, 2}, 2) == [2, 1]
    assert parse_numbers({"choices": ["rupay", "[2]", 7]}, {1, 2}, 2, {"rupay": 2}) == [2]
    assert parse_numbers({"choices": [{"number": 1}]}, {1, 2}, 2) == [1]
    assert parse_numbers({"choices": [1, 2]}, {1, 2}, 1) == [1]
    assert parse_numbers({"thinking": "none"}, {1, 2}, 2) == []
    assert parse_numbers({"choices": [True]}, {1}, 2) == []


def test_products_named():
    assert products_named("What is the UPI Lite limit?") == ["upi"]
    assert products_named("RuPay AutoPay pre-debit notification") == ["rupay"]
    assert products_named("RuPay credit cards on UPI") == ["rupay", "upi"]
    assert products_named("What is paid for loss of one limb?") == []


# --- answering questions through the guides -------------------------------------------

def test_a_question_goes_product_topic_circular_tree(tmp_path: Path):
    llm = _StubLLM({"upi/agents.md": [LITE]}, circulars=["lite"])
    result = _retriever(tmp_path, llm).retrieve("What is the UPI Lite limit?")

    navigation = result.reasoning_trace["navigation"]
    assert llm.guides == ["upi/agents.md"]  # UPI is named, so the root guide needs no call
    assert navigation["topics"] == [f"upi/{LITE}"]
    assert set(navigation["candidate_doc_ids"]) == {"lite", "lite-old"}
    assert [d["doc_id"] for d in result.selected_docs] == ["lite"]
    assert [(n.doc_id, n.node_id) for n in result.retrieved_nodes] == [("lite", "0001")]
    assert result.pages_context[0]["text"] == "lite text"


def test_the_root_guide_is_read_when_no_product_is_named(tmp_path: Path):
    llm = _StubLLM({"agents.md": ["RuPay"], "rupay/agents.md": ["RuPay insurance & cardholder benefits"]},
                   circulars=["rupay-insurance"])
    result = _retriever(tmp_path, llm).retrieve("What is paid for loss of one limb?")

    assert llm.guides == ["agents.md", "rupay/agents.md"]
    assert [d["doc_id"] for d in result.selected_docs] == ["rupay-insurance"]


def test_topic_rules_reach_the_circular_choice(tmp_path: Path):
    llm = _StubLLM({"upi/agents.md": [LITE]}, circulars=["lite"])
    retriever = _retriever(tmp_path, llm)
    guide = retriever.catalog.library_dir / "upi" / "upi-lite-circle-123pay" / "agents.md"
    guide.write_text(guide.read_text(encoding="utf-8").replace(NO_RULES, "- Prefer the latest limit circular."),
                     encoding="utf-8")

    retriever.retrieve("What is the UPI Lite limit?")

    assert "Prefer the latest limit circular." in llm.circular_prompts[0]


def test_a_circular_named_by_number_is_read_first(tmp_path: Path):
    llm = _StubLLM({"upi/agents.md": [LITE]}, circulars=["lite"])
    result = _retriever(tmp_path, llm).retrieve("Does UPI OC 210 change the UPI Lite limit?")

    assert [d["doc_id"] for d in result.selected_docs] == ["mandate", "lite"]
    assert result.selected_docs[0]["reason"] == "named in the question"


def test_more_circulars_than_allowed_get_a_final_choice(tmp_path: Path):
    llm = _StubLLM({"upi/agents.md": [LITE, "Mandate & recurring payments"]},
                   circulars=["lite", "lite-old", "mandate"])
    retriever = _retriever(tmp_path, llm)
    retriever.config.retrieval.max_docs_to_retrieve = 2

    result = retriever.retrieve("UPI Lite and AutoPay limits")

    # The stub's final choice reverses the order it is shown; two are kept.
    assert [d["doc_id"] for d in result.selected_docs] == ["mandate", "lite-old"]
    assert result.reasoning_trace["navigation"]["steps"][-1]["guide"] == "final choice"


def test_nothing_is_retrieved_when_no_topic_is_chosen(tmp_path: Path):
    result = _retriever(tmp_path, _StubLLM({})).retrieve("What is the UPI Lite limit?")
    assert result.selected_docs == [] and result.pages_context == []


# --- placing new circulars ---------------------------------------------------------

def test_a_placed_circular_keeps_its_topics(tmp_path: Path):
    catalog = _catalog(tmp_path)
    tree = _tree("new", "rupay", "NPCI/2025-26/RuPay/050", "Something new")
    catalog.save_document_tree(tree, routed_topics=["RuPay card servicing & operations", "Not a topic"])
    catalog.save_document_tree(tree)  # saved again without a choice: the placement is kept

    entry = {e.doc_id: e for e in catalog.load_catalog()}["new"]
    assert entry.routed_topics == ["RuPay card servicing & operations", "Not a topic"]
    assert entry.topics == ["RuPay card servicing & operations"]  # labels the product lacks are ignored


def test_place_reads_the_product_guide(tmp_path: Path):
    catalog = _catalog(tmp_path)
    config = _config(tmp_path)
    navigator = LibraryNavigator(config, _StubLLM({"rupay/agents.md": ["RuPay insurance & cardholder benefits"]}),
                                 catalog.library_dir)

    assert navigator.place("rupay", "NPCI/2026-27/RuPay/052", "Insurance claims", "Claim process") == [
        "RuPay insurance & cardholder benefits"
    ]
    assert LibraryNavigator(config, _StubLLM({}), catalog.library_dir).place("rupay", "", "x", "") == []
    assert navigator.place("netc", "", "x", "") == []  # no guide for this product
    assert navigator.choose_circulars("q", Route(), 4) == ([], [])


def test_default_output_uses_the_root_library_and_others_their_own(tmp_path: Path):
    from pageindex_rag.catalog import PageIndexCatalog
    from pageindex_rag.config import PROJECT_ROOT

    assert PageIndexCatalog(PROJECT_ROOT / "outputs" / "pageindex").library_dir == PROJECT_ROOT / "library"
    assert PageIndexCatalog(tmp_path).library_dir == tmp_path / "library"


def test_filing_a_circular_has_no_topic_limit(tmp_path):
    topics = ["Limits", "Disputes", "Settlement", "Security", "Branding"]
    guide = tmp_path / "upi" / "agents.md"
    guide.parent.mkdir(parents=True)
    guide.write_text(
        "\n".join(f"### {n}. [{name}]({name.lower()}/agents.md)" for n, name in enumerate(topics, 1)),
        encoding="utf-8",
    )
    navigator = LibraryNavigator(PipelineConfig(), _StubLLM({"upi/agents.md": topics}), tmp_path)

    filed, _ = navigator.choose(guide, "New circular:")
    searched, _ = navigator.choose(guide, "User question: x", 2)

    assert [title for title, _ in filed] == topics
    assert [title for title, _ in searched] == topics[:2]

