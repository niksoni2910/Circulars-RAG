"""Tests for keeping tree-search and answer prompts inside the model's context window."""

import json
from typing import Any, Dict, List

from pageindex_rag.answering import (
    ABSTENTION_PREFIX,
    ANSWER_FALLBACK_PREFIX,
    GroundedAnswerer,
    extract_cited_pages,
    format_page_block,
)
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.config import LLMConfig, PipelineConfig
from pageindex_rag.evaluation import EvalQuestion, score_answer
from pageindex_rag.models import (
    CircularMetadata,
    DocumentTree,
    PageContent,
    PageNode,
    QueryResult,
    RetrievalResult,
)
from pageindex_rag.retrieval import VectorlessRetriever, fit_pages, fit_skeleton
from pipeline import CircularsRAGPipeline


# --- keeping prompts inside the context window ------------------------------------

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


def test_extract_cited_pages_returns_only_cited_context_pages():
    pages = [_page("a", 1, 50), _page("a", 2, 50), _page("b", 1, 50)]
    valid, invalid = extract_cited_pages("Limit is 100 [A, p. 2]. Missing [Z, p. 9].", pages)
    assert [(c["doc_id"], c["page_number"]) for c in valid] == [("a", 2)]
    assert invalid == ["[Z, p. 9]"]


def test_answerer_repairs_invalid_citation_once_and_strips_remaining():
    class _RepairingLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                return "Fact [A, p. 9]."  # p. 9 is not in context
            return "Fact [A, p. 1]. Still bad [NOPE, p. 4]."

    pages = [_page("a", 1, 50), _page("b", 1, 50)]
    retrieval = RetrievalResult(query="q", pages_context=pages)
    llm = _RepairingLLM()
    answer, citations = GroundedAnswerer(PipelineConfig(), llm).answer("q", retrieval)

    assert llm.calls == 2
    assert answer == "Fact [A, p. 1]. Still bad."
    assert [(c["doc_id"], c["page_number"]) for c in citations] == [("a", 1)]


def test_pipeline_query_performs_single_targeted_retry_on_abstention(tmp_path):
    cfg = PipelineConfig(
        llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m"),
        output_dir=tmp_path / "pageindex",
    )
    catalog = PageIndexCatalog(cfg.output_dir)
    for doc_id, circ, title, text in [
        ("wrong", "OC 1", "General Limits", "Transaction cap is Rs 1,00,000."),
        ("mask", "OC 57", "Account Number Masking Protocol", "Display only the last 4 digits."),
    ]:
        meta = CircularMetadata(doc_id=doc_id, filename=f"{doc_id}.pdf", product="upi",
                                circular_number=circ, subject=title, page_count=1)
        node = PageNode(node_id="0001", title=title, start_index=1, end_index=1, summary=text)
        catalog.save_document_tree(DocumentTree(metadata=meta, structure=[node],
                                                pages=[PageContent(page_number=1, text=text)]))

    class _RetryLLM:
        def __init__(self):
            self.answer_calls = 0

        def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
            self.answer_calls += 1
            user = messages[-1]["content"]
            if "Display only the last 4 digits" in user:
                return "Apps may display only the last 4 digits [OC 57, p. 1]."
            return f"{ABSTENTION_PREFIX} Account number masking is missing."

    rag = CircularsRAGPipeline(config=cfg)
    llm = _RetryLLM()
    rag.llm = llm
    rag.retriever.llm = llm
    rag.answerer.llm = llm
    rag.retriever.navigator.route = lambda q: type("R", (), {"products": ["upi"], "topics": [], "steps": []})()
    rag.retriever.navigator.index_terms = lambda q: ["account number masking"]
    rag.retriever.navigator.choose_circulars = lambda q, r, m, idx: (["wrong"], [])
    rag.retriever._search_document_tree = lambda q, tree: ([{"node_id": "0001", "reason": "matched"}], "ok")

    result = rag.query("How many digits of the account number may apps display?")

    assert "last 4 digits" in result.answer
    assert [(c["doc_id"], c["page_number"]) for c in result.citations] == [("mask", 1)]
    assert result.retrieval.reasoning_trace["targeted_retry"]["added_doc_ids"] == ["mask"]
    assert llm.answer_calls == 2
