#!/usr/bin/env python3
"""Refresh stored section summaries and descriptions without re-reading PDFs.

Usage:
    python resummarize_index.py
    python resummarize_index.py --ids Circular_24_Corporate_disbursement_through_UPI_924_3908eeb9
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import create_pipeline
from pageindex_rag.catalog import load_term_index


def _section_count(nodes) -> int:
    return sum(1 + _section_count(node.nodes) for node in nodes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh summaries from stored PageIndex page text.")
    parser.add_argument("--ids", nargs="+", help="Only refresh these document IDs")
    parser.add_argument("--dry-run", action="store_true", help="List selected documents without changing data")
    args = parser.parse_args()

    pipeline = create_pipeline()
    catalog = pipeline.catalog
    entries = catalog.load_catalog()
    by_id = {entry.doc_id: entry for entry in entries}
    selected_ids = set(args.ids) if args.ids else set(by_id)
    unknown = selected_ids - set(by_id)
    if unknown:
        print(f"Unknown document IDs: {', '.join(sorted(unknown))}")
        return 2
    selected = [entry for entry in entries if entry.doc_id in selected_ids]
    if args.dry_run:
        print(f"Selected {len(selected)} document(s); no changes made.")
        for entry in selected:
            print(f"  {entry.doc_id}")
        return 0
    if not pipeline.config.llm.is_configured:
        print("LLM is not configured; set the model endpoint in .env before refreshing summaries.")
        return 2

    started = time.time()
    descriptions: Dict[str, str] = {}
    failures: List[Tuple[str, str]] = []
    section_total = 0
    print(f"Refreshing summaries for {len(selected)} document(s) from stored page text.", flush=True)

    for number, entry in enumerate(selected, 1):
        try:
            tree = catalog.load_document_tree(entry.doc_id)
            pipeline.indexer.resummarize_tree(tree)
            catalog.write_tree(tree)
            descriptions[entry.doc_id] = tree.metadata.doc_description
            section_total += _section_count(tree.structure)
            print(f"[{number}/{len(selected)}] OK   {entry.doc_id}", flush=True)
        except Exception as exc:
            failures.append((entry.doc_id, f"{type(exc).__name__}: {exc}"))
            print(f"[{number}/{len(selected)}] FAIL {entry.doc_id}: {type(exc).__name__}: {exc}", flush=True)

    if descriptions:
        # Saving the catalog regenerates every library guide from it.
        catalog.save_catalog([
            e.model_copy(update={"doc_description": descriptions[e.doc_id]}) if e.doc_id in descriptions else e
            for e in catalog.load_catalog()
        ])
        entries = catalog.load_catalog()
        index = load_term_index(catalog.output_dir, catalog.trees_dir, entries)
        print(
            f"Updated {len(descriptions)} catalog descriptions, the library guides, "
            f"and {len(index.sections)} term-index sections.",
            flush=True,
        )

    elapsed = time.time() - started
    print(
        f"Finished in {elapsed:.1f}s: {len(descriptions)} documents, {section_total} section summaries, "
        f"{len(failures)} failures.",
        flush=True,
    )
    if failures:
        print("Retry failed document IDs with --ids:", flush=True)
        for doc_id, error in failures:
            print(f"  {doc_id}: {error}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
