"""Tests for keeping tree-search and answer prompts inside the model's context window."""

import json
from typing import Any, Dict, List

from pageindex_rag.answerer import ANSWER_FALLBACK_PREFIX, GroundedAnswerer, format_page_block
from pageindex_rag.config import PipelineConfig
from pageindex_rag.evaluation import EvalQuestion, score_answer
from pageindex_rag.models import QueryResult, RetrievalResult
from pageindex_rag.retriever import fit_pages, fit_skeleton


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
