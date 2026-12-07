"""Tests for the evaluation scoring in pageindex_rag/evaluation.py."""

import json
from pathlib import Path

import pytest

from pageindex_rag.evaluation import (
    EvalQuestion,
    check_sources,
    contains_fact,
    load_questions,
    normalize,
    score_answer,
    score_retrieval,
    summarize,
    validate_questions,
)
from pageindex_rag.models import CatalogEntry, QueryResult, RetrievalResult, RetrievedNode

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _question(**overrides) -> EvalQuestion:
    data = {
        "id": "q1",
        "question": "What is the limit?",
        "expected": [{"doc_id": "doc-a", "pages": [2]}, {"doc_id": "doc-b", "pages": [1]}],
        "must_include": [["15000"], ["24 hours"]],
    }
    data.update(overrides)
    return EvalQuestion.model_validate(data)


def _retrieval(selected, nodes, context) -> RetrievalResult:
    return RetrievalResult(
        query="q",
        selected_docs=[{"doc_id": d} for d in selected],
        retrieved_nodes=[
            RetrievedNode(doc_id=d, filename=f"{d}.pdf", node_id="0001", title="t",
                          start_index=start, end_index=end)
            for d, start, end in nodes
        ],
        pages_context=[{"doc_id": d, "page_number": p} for d, p in context],
    )


def test_normalize_smooths_currency_ordinals_and_commas():
    assert normalize("Limit ₹15,000/- from 1st August, 2024") == "limit rs 15000/- from 1 august 2024"
    assert normalize("Rs.1,00,000") == "rs 100000"
    # "rs." inside ordinary words is left alone
    assert normalize("All members.") == "all members."


def test_contains_fact_matches_whole_words_only():
    assert contains_fact("The limit is ₹10,000 per transaction", ["10000"])
    assert not contains_fact("The limit is 210,000", ["10000"])
    assert contains_fact("Effective 10th November 2022", ["10 november 2022"])
    assert contains_fact("a 0.20% incentive", ["0.20%"])
    assert not contains_fact("nothing here", ["5412", "digital gold"])


def test_score_retrieval_reports_whether_navigation_reached_a_source():
    q = _question()
    retrieval = _retrieval(["x"], [], [])
    retrieval.reasoning_trace = {"navigation": {"topics": ["upi/Limits"], "candidate_doc_ids": ["x", "doc-b"]}}
    scores = score_retrieval(q, retrieval)
    assert scores["navigation_hit"] is True and scores["navigation_topics"] == ["upi/Limits"]
    retrieval.reasoning_trace = {"navigation": {"topics": ["upi/QR"], "candidate_doc_ids": ["x"]}}
    assert score_retrieval(q, retrieval)["navigation_hit"] is False


def test_score_retrieval_reports_recall_precision_and_mrr():
    q = _question()
    retrieval = _retrieval(["doc-a", "doc-b", "doc-c"], [("doc-a", 1, 2)], [("doc-a", 2)])
    scores = score_retrieval(q, retrieval)
    assert scores["mrr"] == 1.0
    assert scores["recall_at_5"] is True
    assert scores["recall_at_10"] is True
    assert scores["precision_at_5"] == 0.667


def test_score_retrieval_checks_each_stage_separately():
    q = _question()
    # Right circular, node covers pages 1-3 (includes expected page 2), but the
    # page cap dropped page 2 from the context.
    retrieval = _retrieval(["x", "doc-a"], [("doc-a", 1, 3)], [("doc-a", 1)])
    scores = score_retrieval(q, retrieval)
    assert scores["stage1_hit"] and scores["stage1_rank"] == 2
    assert scores["stage2_hit"]
    assert not scores["context_hit"]

    # Right circular, wrong section
    scores = score_retrieval(q, _retrieval(["doc-a"], [("doc-a", 4, 5)], [("doc-a", 4)]))
    assert scores["stage1_hit"] and not scores["stage2_hit"]

    # Expected page of a different acceptable circular
    scores = score_retrieval(q, _retrieval(["doc-b"], [("doc-b", 1, 1)], [("doc-b", 1)]))
    assert scores["stage1_hit"] and scores["stage2_hit"] and scores["context_hit"]


def test_score_answer_requires_every_fact_and_a_correct_citation():
    q = _question()
    retrieval = _retrieval([], [], [])
    good = QueryResult(query="q", answer="Up to ₹15,000, notified 24 hours before.",
                       citations=[{"doc_id": "doc-a", "page_number": 2}], retrieval=retrieval)
    scores = score_answer(q, good)
    assert scores["answer_correct"] and scores["missing_facts"] == [] and scores["citation_hit"]
    assert scores["citation_precision"] == 1.0
    assert scores["citation_coverage"] == 0.5

    partial = QueryResult(query="q", answer="Up to Rs 15000.",
                          citations=[{"doc_id": "doc-a", "page_number": 3}], retrieval=retrieval)
    scores = score_answer(q, partial)
    assert not scores["answer_correct"]
    assert scores["missing_facts"] == ["24 hours"]
    assert not scores["citation_hit"]


def test_check_sources_finds_facts_missing_from_pages():
    q = _question()
    pages = {("doc-a", 2): "Limit Rs. 15,000.", ("doc-b", 1): "Notice 24 hours prior."}
    assert check_sources(q, lambda d, p: pages.get((d, p), "")) == []
    pages[("doc-b", 1)] = "Notice in advance."
    assert check_sources(q, lambda d, p: pages.get((d, p), "")) == ["24 hours"]


def test_validate_questions_flags_unknown_docs_and_pages():
    entries = [CatalogEntry(doc_id="doc-a", filename="a.pdf", page_count=1)]
    problems = validate_questions([_question()], entries)
    assert any("page 2 outside 1-1" in p for p in problems)
    assert any("doc-b" in p and "not in catalog" in p for p in problems)


def test_summarize_counts_only_stages_that_ran():
    rows = [
        {"navigation_hit": True, "stage1_hit": True, "stage1_rank": 1},
        {"navigation_hit": False, "stage1_hit": True, "stage1_rank": 3},
    ]
    summary = summarize(rows)
    assert summary["stages"]["navigation_hit"]["rate"] == 0.5
    assert summary["stages"]["stage1_hit"]["rate"] == 1.0
    assert "answer_correct" not in summary["stages"]
    assert summary["stage1_mean_rank_when_hit"] == 2.0


def test_load_questions_rejects_duplicate_ids(tmp_path: Path):
    row = json.dumps(_question().model_dump())
    path = tmp_path / "q.jsonl"
    path.write_text(f"# comment\n{row}\n\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)


def test_shipped_question_set_loads():
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.jsonl")
    assert len(questions) >= 50
    assert all(q.must_include for q in questions)


def test_every_source_group_must_be_found():
    question = _question(expected=[
        {"doc_id": "a", "pages": [1], "group": 0},
        {"doc_id": "b", "pages": [2], "group": 1},
        {"doc_id": "c", "pages": [2], "group": 1},
    ])
    assert not question.covers_docs({"a"})
    assert question.covers_docs({"a", "c"})
    assert not question.covers_pages({("a", 1), ("b", 1)})
    assert question.covers_pages({("a", 1), ("b", 2)})
