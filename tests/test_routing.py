"""Tests for Stage 1 routing and for keeping prompts inside the model's context window."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from pageindex_rag.answerer import ANSWER_FALLBACK_PREFIX, GroundedAnswerer, format_page_block
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.config import PipelineConfig
from pageindex_rag.evaluation import EvalQuestion, score_answer
from pageindex_rag.models import CatalogEntry, QueryResult, RetrievalResult
from pageindex_rag.retriever import (
    VectorlessRetriever,
    fit_pages,
    fit_skeleton,
    parse_ratings,
    pick_rated,
)


def _entries(n: int) -> List[CatalogEntry]:
    return [CatalogEntry(doc_id=f"d{i}", filename=f"d{i}.pdf") for i in range(1, n + 1)]


def _ids(selected: List[Dict[str, Any]]) -> List[str]:
    return [item["doc_id"] for item in selected]


# --- reading the model's ratings ---------------------------------------------------

def test_parse_ratings_reads_the_formats_models_return():
    entries = _entries(4)
    assert parse_ratings({"ratings": {"1": 0, "2": 3, "4": "2"}}, entries) == [0, 3, 0, 2]
    assert parse_ratings({"ratings": {"[1]": 1, "3": 2.0}}, entries) == [1, 0, 2, 0]
    assert parse_ratings({"ratings": [3, 0, 1]}, entries) == [3, 0, 1, 0]
    assert parse_ratings({"ratings": [{"n": 2, "rating": 3}, {"number": "4", "score": 1}]}, entries) == [0, 3, 0, 1]


def test_parse_ratings_ignores_bad_values_and_clamps():
    entries = _entries(3)
    ratings = parse_ratings({"ratings": {"1": "high", "2": 7, "3": -1, "9": 3}}, entries)
    assert ratings == [0, 3, 0]
    assert parse_ratings("not json", entries) == [0, 0, 0]
    assert parse_ratings({}, entries) == [0, 0, 0]


def test_parse_ratings_accepts_the_older_selected_docs_answer():
    entries = _entries(3)
    assert parse_ratings({"selected_docs": [{"doc_id": "d3"}, {"doc_id": "missing"}]}, entries) == [0, 0, 3]


# --- choosing circulars from ratings ----------------------------------------------

def test_pick_rated_orders_by_rating_then_candidate_order():
    entries = _entries(6)
    selected = pick_rated(entries, [2, 0, 3, 2, 3, 2], max_docs=4)
    assert _ids(selected) == ["d3", "d5", "d1", "d4"]
    assert selected[0]["reason"].startswith("Stage 1 rating 3/3")


def test_pick_rated_keeps_every_relevant_circular_not_just_the_first():
    # The failure this replaces: the model named two circulars and stopped, while a
    # third relevant one (lexical rank 4) was left out.
    entries = _entries(8)
    assert _ids(pick_rated(entries, [3, 0, 0, 2, 0, 3, 0, 0], max_docs=4)) == ["d1", "d6", "d4"]


def test_pick_rated_falls_back_when_nothing_is_rated_relevant():
    entries = _entries(6)
    assert _ids(pick_rated(entries, [0, 1, 0, 1, 1, 0], max_docs=4)) == ["d2", "d4"]
    assert _ids(pick_rated(entries, [0] * 6, max_docs=4)) == ["d1"]
    assert pick_rated([], [], max_docs=4) == []


# --- Stage 1 end to end with a scripted model ---------------------------------------

class _RatingLLM:
    """Rates catalog entries by keyword; records the prompts it was sent."""

    def __init__(self, relevant: Dict[str, int], fail: bool = False):
        self.relevant = relevant
        self.fail = fail
        self.prompts: List[str] = []

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Any:
        user = messages[-1]["content"]
        self.prompts.append(messages[0]["content"] + user)
        if self.fail:
            raise RuntimeError("model unavailable")
        ratings = {}
        for number, block in re.findall(r"^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", user, re.S | re.M):
            ratings[number] = max((r for word, r in self.relevant.items() if word in block), default=0)
        return {"ratings": ratings}


def _catalog(tmp_path: Path) -> PageIndexCatalog:
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    entries = [
        CatalogEntry(doc_id="mcc-gift", filename="OC 232.pdf", circular_number="OC 232",
                     subject="Classification of MCC for gift card purchase", page_count=2,
                     doc_description="Merchant category code MCC for gift cards bought through UPI."),
        CatalogEntry(doc_id="mcc-std", filename="Circular 34.pdf", circular_number="OC 34",
                     subject="Compliances related to MCC in UPI", page_count=3,
                     doc_description="MCC standardization for merchant onboarding in UPI."),
        CatalogEntry(doc_id="gold", filename="OC 141B.pdf", circular_number="OC 141B",
                     subject="Addendum to OC 141 Safeguarding users on UPI", page_count=1,
                     doc_description="Controls for merchants dealing in digital gold and silver; MCC to use."),
    ]
    entries.extend(
        CatalogEntry(doc_id=f"other-{i}", filename=f"OC {300 + i}.pdf", circular_number=f"OC {300 + i}",
                     subject=f"Unrelated topic {i}", doc_description="Settlement timelines for banks.")
        for i in range(30)
    )
    catalog.save_catalog(entries)
    return catalog


def test_stage1_selects_every_circular_the_model_rates_relevant(tmp_path: Path):
    catalog = _catalog(tmp_path)
    llm = _RatingLLM({"digital gold": 3, "MCC": 2})
    retriever = VectorlessRetriever(PipelineConfig(), llm, catalog)

    selected, trace = retriever._select_documents(
        "Which MCC applies to merchants selling digital gold through UPI?", catalog.load_catalog()
    )

    assert _ids(selected)[0] == "gold"
    assert set(_ids(selected)) == {"gold", "mcc-gift", "mcc-std"}
    assert "ratings in candidate order" in trace
    # Candidates are numbered and sent without the long doc_id lines.
    assert "[1] product:" in llm.prompts[0]
    assert "doc_id:" not in llm.prompts[0]


def test_stage1_keeps_the_top_shortlisted_circular_when_a_slot_is_free(tmp_path: Path):
    catalog = _catalog(tmp_path)
    query = "Which MCC applies to merchants selling digital gold through UPI?"
    top = catalog.shortlist(query, limit=16)[0][0].doc_id
    # The model rates only one circular relevant, and not the lexical top match.
    others = [e for e in catalog.shortlist(query, limit=16)[0] if e.doc_id != top]
    llm = _RatingLLM({others[0].subject: 3})
    retriever = VectorlessRetriever(PipelineConfig(), llm, catalog)

    selected, _ = retriever._select_documents(query, catalog.load_catalog())

    assert _ids(selected) == [others[0].doc_id, top]
    assert selected[1]["reason"].startswith("Top of the CPU shortlist")


def test_stage1_uses_lexical_order_when_the_model_fails(tmp_path: Path):
    catalog = _catalog(tmp_path)
    retriever = VectorlessRetriever(PipelineConfig(), _RatingLLM({}, fail=True), catalog)
    query = "Which MCC applies to merchants selling digital gold through UPI?"

    selected, trace = retriever._select_documents(query, catalog.load_catalog())

    shortlisted, _ = catalog.shortlist(query, limit=16)
    assert _ids(selected) == [e.doc_id for e in shortlisted[:4]]
    assert "used lexical order" in trace


def test_stage1_batches_fit_a_small_context(tmp_path: Path):
    catalog = _catalog(tmp_path)
    config = PipelineConfig()
    config.llm.context_tokens = 700
    llm = _RatingLLM({"digital gold": 3})
    retriever = VectorlessRetriever(config, llm, catalog)
    query = "Which MCC applies to merchants selling digital gold through UPI?"

    batches = retriever._rating_batches(query, catalog.shortlist(query, 16)[0], batch_size=16)
    selected, _ = retriever._select_documents(query, catalog.load_catalog())

    assert len(batches) > 1
    assert sorted(i for batch in batches for i, _ in batch) == list(range(sum(len(b) for b in batches)))
    for prompt in llm.prompts:
        assert len(prompt) / 3.0 + 220 <= 700
    assert _ids(selected)[0] == "gold"


# --- Stage 2 and Stage 3 prompt sizes -----------------------------------------------

def _page(doc: str, number: int, chars: int) -> Dict[str, Any]:
    return {"doc_id": doc, "filename": f"{doc}.pdf", "circular_number": doc.upper(), "date": "",
            "subject": "", "page_number": number, "text": "x" * chars}


def test_fit_pages_takes_pages_in_turn_from_each_circular():
    doc_pages = [[_page("a", p, 100) for p in (5, 2, 9)], [_page("b", 1, 100)], [_page("c", p, 100) for p in (3, 4)]]
    chosen = fit_pages(doc_pages, max_pages=4, budget_chars=100_000)
    # Round 1: a5, b1, c3; round 2: a2 (the page limit stops c4). Grouped by circular, then page.
    assert [(p["doc_id"], p["page_number"]) for p in chosen] == [("a", 2), ("a", 5), ("b", 1), ("c", 3)]


def test_fit_pages_stays_within_the_budget():
    doc_pages = [[_page("a", 1, 3000), _page("a", 2, 3000)], [_page("b", 1, 500), _page("b", 2, 3000)]]
    budget = 4000
    chosen = fit_pages(doc_pages, max_pages=20, budget_chars=budget)
    assert [(p["doc_id"], p["page_number"]) for p in chosen] == [("a", 1), ("b", 1)]
    assert sum(len(format_page_block(p)) + 2 for p in chosen) <= budget


def test_fit_pages_cuts_a_first_page_that_is_too_large():
    chosen = fit_pages([[_page("a", 1, 10_000)]], max_pages=20, budget_chars=2000)
    assert len(chosen) == 1
    assert len(format_page_block(chosen[0])) + 2 <= 2000


def test_fit_skeleton_shrinks_large_trees_only():
    small = [{"node_id": "0001", "title": "Intro", "start_index": 1, "end_index": 1, "summary": "short"}]
    assert fit_skeleton(small, 10_000) == json.dumps(small, indent=2, ensure_ascii=False)

    large = [
        {"node_id": f"{i:04d}", "title": f"Section {i}", "start_index": i, "end_index": i,
         "summary": "word " * 120, "nodes": [{"node_id": f"{i:04d}a", "title": "Child", "start_index": i,
                                              "end_index": i, "summary": "word " * 80}]}
        for i in range(1, 30)
    ]
    text = fit_skeleton(large, 6000)
    assert len(text) <= 6000
    parsed = json.loads(text)
    assert [n["node_id"] for n in parsed] == [n["node_id"] for n in large]
    assert parsed[0]["nodes"][0]["title"] == "Child"


# --- answer step -------------------------------------------------------------------

class _ContextLimitedLLM:
    """Rejects prompts longer than max_chars the way Ollama does."""

    def __init__(self, max_chars: int):
        self.max_chars = max_chars
        self.calls = 0

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        self.calls += 1
        if sum(len(m["content"]) for m in messages) > self.max_chars:
            raise RuntimeError("the prompt is longer than the context length currently available to the model")
        return "Answer [A, p. 1]"


def test_answerer_retries_with_fewer_pages_when_over_the_context():
    pages = [_page("a", p, 1000) for p in range(1, 9)]
    retrieval = RetrievalResult(query="q", pages_context=pages)
    llm = _ContextLimitedLLM(max_chars=5000)
    answer, citations = GroundedAnswerer(PipelineConfig(), llm).answer("q", retrieval)
    assert answer == "Answer [A, p. 1]"
    assert llm.calls > 1
    assert 1 <= len(citations) < len(pages)


def test_page_dump_is_not_scored_as_a_correct_answer():
    question = EvalQuestion(id="q", question="q?", expected=[{"doc_id": "a", "pages": [1]}],
                            must_include=[["10,000"]])
    dump = QueryResult(query="q?", answer=ANSWER_FALLBACK_PREFIX + " ... limit of 10,000 ...",
                       citations=[], retrieval=RetrievalResult(query="q?"))
    scored = score_answer(question, dump)
    assert scored["answer_generated"] is False
    assert scored["answer_correct"] is False
