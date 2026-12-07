"""Evaluation of the three pipeline stages against a hand-checked question set.

Each question names the circular(s) and page(s) that hold its answer, and the
facts the answer must state. Stages are scored separately so a failure can be
traced to the stage that caused it:

- Navigation: the topics the agents.md guides led to hold an expected circular
  (or the question named it by number).
- Selection: an expected circular is among those chosen from the topic guides.
- Tree search: a selected tree node covers an expected page.
- Context: an expected page survived the page cap and reached the answer step.
- Answer: every required fact appears in the answer.
- Citation: a citation points to an expected circular and page.
"""

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from .answerer import ANSWER_FALLBACK_PREFIX

from pageindex_rag.models import CatalogEntry, QueryResult, RetrievalResult


class ExpectedSource(BaseModel):
    """A circular that answers the question, and the pages that hold the answer."""

    doc_id: str
    pages: List[int] = Field(default_factory=list)
    # Sources with one group are alternatives; every group must be found (one
    # group per part of a question that spans several topics).
    group: int = 0


class EvalQuestion(BaseModel):
    """One evaluation question with its expected sources and required facts."""

    id: str
    question: str
    expected: List[ExpectedSource] = Field(
        ..., min_length=1, description="Any one source of each group counts as correct"
    )
    must_include: List[List[str]] = Field(
        default_factory=list,
        description="Facts the answer must state; each inner list holds acceptable wordings",
    )
    tags: List[str] = Field(default_factory=list)
    notes: str = ""
    reviewed: bool = False

    @property
    def expected_doc_ids(self) -> Set[str]:
        return {source.doc_id for source in self.expected}

    @property
    def expected_pages(self) -> Set[Tuple[str, int]]:
        return {(source.doc_id, page) for source in self.expected for page in source.pages}

    def covers_docs(self, doc_ids: Set[str]) -> bool:
        """True when doc_ids holds a source of every group."""
        found = {source.group for source in self.expected if source.doc_id in doc_ids}
        return found == {source.group for source in self.expected}

    def covers_pages(self, pages: Set[Tuple[str, int]]) -> bool:
        """True when pages holds an expected page of every group."""
        found = {
            source.group for source in self.expected
            if any((source.doc_id, page) in pages for page in source.pages)
        }
        return found == {source.group for source in self.expected}


def load_questions(path: Path) -> List[EvalQuestion]:
    """Load questions from a JSON Lines file. Blank lines and '#' lines are skipped."""
    questions: List[EvalQuestion] = []
    seen: Set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            question = EvalQuestion.model_validate(json.loads(stripped))
        except Exception as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        if question.id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate question id '{question.id}'")
        seen.add(question.id)
        questions.append(question)
    return questions


def validate_questions(
    questions: Iterable[EvalQuestion], entries: Iterable[CatalogEntry]
) -> List[str]:
    """Return problems that would make a question unscorable against this catalog."""
    page_counts = {entry.doc_id: entry.page_count for entry in entries}
    problems: List[str] = []
    for question in questions:
        for source in question.expected:
            if source.doc_id not in page_counts:
                problems.append(f"{question.id}: doc_id not in catalog: {source.doc_id}")
                continue
            if not source.pages:
                problems.append(f"{question.id}: no pages given for {source.doc_id}")
            for page in source.pages:
                if not 1 <= page <= page_counts[source.doc_id]:
                    problems.append(
                        f"{question.id}: page {page} outside 1-{page_counts[source.doc_id]} "
                        f"for {source.doc_id}"
                    )
    return problems


def check_sources(
    question: EvalQuestion, page_text: Callable[[str, int], str]
) -> List[str]:
    """Return required facts that appear on none of the question's expected pages.

    `page_text(doc_id, page)` returns the indexed text of one page. A fact that
    is missing here is either mislabelled or garbled by text extraction/OCR,
    and the question should be checked against the PDF.
    """
    pages = sorted(question.expected_pages)
    texts = [page_text(doc_id, page) for doc_id, page in pages]
    return [
        wordings[0]
        for wordings in question.must_include
        if not any(contains_fact(text, wordings) for text in texts)
    ]


_ORDINAL_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")


def normalize(text: str) -> str:
    """Lower-case text and smooth over formatting that does not change meaning.

    "₹15,000/-" -> "rs 15000/-", "1st August, 2024" -> "1 august 2024".
    """
    text = text.lower().replace("₹", " rs ")
    text = re.sub(r"\b(?:rs|inr)\.?(?=\s*\d)", "rs ", text)
    text = text.replace("–", "-").replace("—", "-").replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 15,000 -> 15000
    text = text.replace(",", " ")
    text = _ORDINAL_RE.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_fact(text: str, wordings: Sequence[str]) -> bool:
    """True when any wording appears in the text as whole words.

    Whole-word matching stops "10000" from matching inside "210000".
    """
    haystack = normalize(text)
    for wording in wordings:
        needle = normalize(wording)
        if not needle:
            continue
        start = r"(?<![\w])" if needle[0].isalnum() else ""
        end = r"(?![\w])" if needle[-1].isalnum() else ""
        if re.search(start + re.escape(needle) + end, haystack):
            return True
    return False


def _first_rank(doc_ids: Sequence[str], expected: Set[str]) -> Optional[int]:
    for rank, doc_id in enumerate(doc_ids, start=1):
        if doc_id in expected:
            return rank
    return None


def score_retrieval(question: EvalQuestion, retrieval: RetrievalResult) -> Dict[str, Any]:
    """Score navigation, circular selection, tree search and the page context."""
    selected_ids = [doc.get("doc_id", "") for doc in retrieval.selected_docs]
    navigation = retrieval.reasoning_trace.get("navigation", {})
    candidates = set(navigation.get("candidate_doc_ids", []))
    stage1_rank = _first_rank(selected_ids, question.expected_doc_ids)

    node_pages = {
        (node.doc_id, page)
        for node in retrieval.retrieved_nodes
        for page in range(node.start_index, node.end_index + 1)
    }
    context_pages = {(item["doc_id"], item["page_number"]) for item in retrieval.pages_context}

    recall_at_5 = question.covers_docs(set(selected_ids[:5]))
    recall_at_10 = question.covers_docs(set(selected_ids[:10]))
    precision_at_5 = (
        len(set(selected_ids[:5]) & question.expected_doc_ids) / min(5, len(selected_ids[:5]))
        if selected_ids else 0.0
    )
    return {
        "navigation_topics": navigation.get("topics", []),
        "navigation_hit": question.covers_docs(candidates),
        "selected_doc_ids": selected_ids,
        "stage1_hit": question.covers_docs(set(selected_ids)),
        "stage1_rank": stage1_rank,
        "stage2_hit": question.covers_pages(node_pages),
        "context_hit": question.covers_pages(context_pages),
        "retrieved_pages": sorted(f"{doc_id}#p{page}" for doc_id, page in node_pages),
        "context_page_count": len(context_pages),
        "mrr": (1.0 / stage1_rank) if stage1_rank else 0.0,
        "recall_at_5": recall_at_5,
        "recall_at_10": recall_at_10,
        "precision_at_5": round(precision_at_5, 3),
    }


def score_answer(question: EvalQuestion, result: QueryResult) -> Dict[str, Any]:
    """Score the answer text for required facts, and the citations for location."""
    # When the LLM call fails the answer is a dump of retrieved pages; it may contain
    # the facts verbatim but is not an answer, so it never counts as correct.
    generated = not result.answer.startswith(ANSWER_FALLBACK_PREFIX)
    missing = [
        wordings[0] for wordings in question.must_include if not contains_fact(result.answer, wordings)
    ]
    cited = {(c.get("doc_id", ""), c.get("page_number")) for c in result.citations}
    expected_citations = cited & question.expected_pages
    return {
        "answer_generated": generated,
        "answer_correct": (generated and not missing) if question.must_include else None,
        "missing_facts": missing,
        "citation_hit": question.covers_pages(cited),
        "citation_precision": round(len(expected_citations) / len(cited), 3) if cited else 0.0,
        "citation_coverage": round(
            len(expected_citations) / len(question.expected_pages), 3
        ) if question.expected_pages else 0.0,
        "answer": result.answer,
        "elapsed_seconds": result.elapsed_seconds,
    }


_RATE_KEYS = (
    ("navigation_hit", "Navigate  chosen topics hold a source"),
    ("stage1_hit", "Select    chosen circulars include a source"),
    ("stage2_hit", "Tree      tree search reached an expected page"),
    ("context_hit", "Context   expected page reached the answer step"),
    ("answer_generated", "Answer    LLM produced an answer (no page dump)"),
    ("answer_correct", "Answer    states every required fact"),
    ("citation_hit", "Citation  cites an expected circular and page"),
)


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Hit rates per stage, counting only questions where the stage was run."""
    summary: Dict[str, Any] = {"questions": len(results), "stages": {}}
    for key, label in _RATE_KEYS:
        values = [r[key] for r in results if r.get(key) is not None]
        if values:
            hits = sum(1 for value in values if value)
            summary["stages"][key] = {
                "label": label,
                "hits": hits,
                "total": len(values),
                "rate": round(hits / len(values), 3),
            }
    ranks = [r["stage1_rank"] for r in results if r.get("stage1_rank")]
    for key in (
        "mrr", "recall_at_5", "recall_at_10",
        "precision_at_5", "citation_precision", "citation_coverage",
    ):
        values = [r[key] for r in results if r.get(key) is not None]
        if values:
            summary[key] = round(sum(values) / len(values), 3)
    if ranks:
        summary["stage1_mean_rank_when_hit"] = round(sum(ranks) / len(ranks), 2)
    return summary
