#!/usr/bin/env python3
"""
CLI & Interactive Query Tool for Circulars PageIndex RAG.

Usage:
    python query.py "What is the UPI inward credit limit for P2PM merchants?"
    python query.py "Explain UPI HELP Assistant pilot" --show-trace
    python query.py   # Interactive mode
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import create_pipeline


def print_result(result, show_trace: bool = False) -> None:
    print("\n" + "=" * 72)
    print("ANSWER")
    print("=" * 72)
    print(result.answer)

    if result.citations:
        print("\n" + "-" * 72)
        print("CITATIONS")
        print("-" * 72)
        for c in result.citations:
            print(f"  - {c['circular_number']} ({c['date']}) | {c['filename']} | Page {c['page_number']}")

    if show_trace:
        print("\n" + "-" * 72)
        print("PAGEINDEX REASONING TRACE (Vectorless)")
        print("-" * 72)
        navigation = result.retrieval.reasoning_trace.get("navigation", {})
        print("Navigation (agents.md guides):")
        for step in navigation.get("steps", []):
            print(f"  {step['guide']}: {', '.join(step['chosen']) or 'nothing chosen'} -> {step['reason']}")
        for d in result.retrieval.selected_docs:
            print(f"  Selected: {d['doc_id']} -> {d.get('reason', '')}")

        print("\nTree search (PageIndex sections):")
        for node in result.retrieval.retrieved_nodes:
            print(
                f"  [{node.circular_number or node.filename}] "
                f"Node {node.node_id} '{node.title}' (pp. {node.start_index}-{node.end_index}) "
                f"-> {node.reason}"
            )

    print(f"\n[Model: {result.model_used} | Time: {result.elapsed_seconds}s]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query NPCI circulars using PageIndex vectorless RAG.")
    parser.add_argument("question", nargs="?", help="Question to ask (omit for interactive mode)")
    parser.add_argument("--show-trace", action="store_true", help="Print the navigation and tree-search trace")
    parser.add_argument("--json", action="store_true", help="Output full QueryResult as JSON")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    pipeline = create_pipeline()
    stats = pipeline.get_stats()
    if stats["total_indexed"] == 0:
        print("No indexed circulars found. Run `python batch_index.py` first.")
        sys.exit(1)

    if args.question:
        try:
            result = pipeline.query(args.question)
        except Exception as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if args.json:
            print(result.model_dump_json(indent=2))
        else:
            print_result(result, show_trace=args.show_trace)
        return

    # Interactive mode
    print(f"Circulars PageIndex RAG ({stats['total_indexed']} circulars indexed). Type 'exit' to quit.")
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        try:
            result = pipeline.query(q)
            print_result(result, show_trace=args.show_trace)
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    # A Windows console or pipe may use cp1252, which cannot print "₹".
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
