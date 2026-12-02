#!/usr/bin/env python3
"""
Measure each pipeline stage against the question set in eval/questions.jsonl.

Modes (each includes the ones before it):
    shortlist   CPU shortlist only; no LLM calls, finishes in seconds
    retrieval   + Stage 1 document selection and Stage 2 tree search
    full        + Stage 3 answer and citations (default)

Usage:
    python eval.py --mode shortlist
    python eval.py --mode retrieval --limit 10
    python eval.py --ids upi-biometric-limit rupay-autopay-afa
    python eval.py --tag names_circular

Results are written to outputs/eval/<date-time>/results.jsonl and summary.json.
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import create_pipeline
from pageindex_rag.evaluation import (
    check_sources,
    load_questions,
    score_answer,
    score_retrieval,
    score_shortlist,
    summarize,
    validate_questions,
)

MODES = ("shortlist", "retrieval", "full")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the PageIndex RAG stages.")
    parser.add_argument("--questions", default="eval/questions.jsonl", help="Question set (JSON Lines)")
    parser.add_argument("--mode", choices=MODES, default="full", help="How far through the pipeline to run")
    parser.add_argument("--ids", nargs="+", help="Only these question ids")
    parser.add_argument("--tag", action="append", help="Only questions with this tag (repeatable)")
    parser.add_argument("--limit", type=int, help="Stop after this many questions")
    parser.add_argument("--shortlist-size", type=int, default=16, help="Shortlist size (the retriever uses 16)")
    parser.add_argument("--out", default="outputs/eval", help="Folder for result runs")
    parser.add_argument("--check-sources", action="store_true",
                        help="Only check that each required fact appears on its expected page; no LLM calls")
    parser.add_argument("--verbose", action="store_true", help="Show pipeline logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR,
        format="%(levelname)s %(name)s: %(message)s",
    )

    questions = load_questions(PROJECT_ROOT / args.questions)
    if args.ids:
        wanted = set(args.ids)
        questions = [q for q in questions if q.id in wanted]
        unknown = wanted - {q.id for q in questions}
        if unknown:
            print(f"Unknown question ids: {', '.join(sorted(unknown))}")
            return 2
    if args.tag:
        questions = [q for q in questions if set(args.tag) & set(q.tags)]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print("No questions selected.")
        return 2

    rag = create_pipeline()
    entries = rag.catalog.load_catalog()
    problems = validate_questions(questions, entries)
    if problems:
        print("The question set does not match the current catalog:")
        for problem in problems:
            print(f"  - {problem}")
        print("Fix the doc_ids/pages, or re-index the missing circulars, then rerun.")
        return 2

    if args.check_sources:
        return _check_sources(rag, questions)

    run_dir = PROJECT_ROOT / args.out / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    mode_index = MODES.index(args.mode)

    print(f"Evaluating {len(questions)} question(s), mode={args.mode}, catalog={len(entries)} circulars")
    results = []
    started = time.time()
    with results_path.open("w", encoding="utf-8") as out:
        for n, question in enumerate(questions, start=1):
            row = {"id": question.id, "question": question.question, "tags": question.tags,
                   "reviewed": question.reviewed}
            shortlisted, confidence = rag.catalog.shortlist(question.question, limit=args.shortlist_size)
            row.update(score_shortlist(question, [e.doc_id for e in shortlisted], confidence))

            try:
                if mode_index == 1:
                    row.update(score_retrieval(question, rag.retrieve(question.question)))
                elif mode_index == 2:
                    result = rag.query(question.question)
                    row.update(score_retrieval(question, result.retrieval))
                    row.update(score_answer(question, result))
            except Exception as exc:  # keep going; record the failure against this question
                row["error"] = f"{type(exc).__name__}: {exc}"

            results.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{n}/{len(questions)}] {_marks(row)}  {question.id}")

    summary = summarize(results)
    summary.update({
        "mode": args.mode,
        "questions_file": args.questions,
        "catalog_size": len(entries),
        "unreviewed_questions": sum(1 for q in questions if not q.reviewed),
        "errors": sum(1 for r in results if "error" in r),
        "elapsed_seconds": round(time.time() - started, 1),
    })
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print_summary(summary, results)
    print(f"\nResults: {results_path.relative_to(PROJECT_ROOT)}")
    return 0


def _check_sources(rag, questions) -> int:
    """Report required facts that are not on any expected page of the indexed text."""
    trees = {}

    def page_text(doc_id: str, page: int) -> str:
        if doc_id not in trees:
            trees[doc_id] = rag.catalog.load_document_tree(doc_id)
        found = trees[doc_id].get_pages_text(page, page)
        return found[0].text if found else ""

    # Questions tagged "ocr_symbol" state the fact as printed in the PDF, while the
    # indexed text garbles it (e.g. the rupee sign read as "2"). They are listed
    # but not counted as failures.
    flagged = known = 0
    for question in questions:
        missing = check_sources(question, page_text)
        if not missing:
            continue
        is_known = "ocr_symbol" in question.tags
        known += is_known
        flagged += not is_known
        label = "known OCR difference" if is_known else "NOT FOUND"
        print(f"{question.id}: {label} on expected pages: {', '.join(missing)}")
        if question.notes:
            print(f"    note: {question.notes}")
    ok = len(questions) - flagged - known
    print(f"\n{ok}/{len(questions)} questions have every required fact on an expected page; "
          f"{known} known OCR difference(s), {flagged} to fix.")
    return 1 if flagged else 0


def _marks(row) -> str:
    """Compact per-question status, e.g. 'S+ 1+ 2- C- G+ A- R-'."""
    parts = []
    for key, short in (("shortlist_hit", "S"), ("stage1_hit", "1"), ("stage2_hit", "2"),
                       ("context_hit", "C"), ("answer_generated", "G"), ("answer_correct", "A"),
                       ("citation_hit", "R")):
        if row.get(key) is not None:
            parts.append(f"{short}{'+' if row[key] else '-'}")
    if "error" in row:
        parts.append("ERROR")
    return " ".join(parts)


def _print_summary(summary, results) -> None:
    print("\n" + "=" * 64)
    for stage in summary["stages"].values():
        print(f"{stage['label']:<52} {stage['hits']:>3}/{stage['total']:<3} {stage['rate']:>6.1%}")
    if "stage1_mean_rank_when_hit" in summary:
        print(f"Stage 1 mean rank of the first correct circular: {summary['stage1_mean_rank_when_hit']}")
    if summary["errors"]:
        print(f"Errors: {summary['errors']} (see results.jsonl)")
    if summary["unreviewed_questions"]:
        print(f"Note: {summary['unreviewed_questions']} question(s) are not yet marked reviewed.")
    print("=" * 64)

    # The earliest stage that failed is where to look first. A shortlist miss
    # only counts when the retriever used the shortlist (confidence >= 0.25).
    first_failures = {}
    for row in results:
        for key in ("shortlist_hit", "stage1_hit", "stage2_hit", "context_hit", "answer_generated", "answer_correct"):
            if key == "shortlist_hit" and not row.get("shortlist_used"):
                continue
            if row.get(key) is False:
                first_failures.setdefault(key, []).append(row["id"])
                break
    if first_failures:
        print("Earliest failing stage per question:")
        for key, ids in first_failures.items():
            print(f"  {key:<15} {', '.join(ids)}")


if __name__ == "__main__":
    sys.exit(main())
