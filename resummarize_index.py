#!/usr/bin/env python3
"""Refresh stored section summaries and descriptions without re-reading PDFs.

Usage:
    python resummarize_index.py
    python resummarize_index.py --ids Circular_24_Corporate_disbursement_through_UPI_924_3908eeb9
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import create_pipeline
from pageindex_rag.library import one_line_summary, read_placements
from pageindex_rag.term_index import load_term_index


_CIRCULAR_LINE = re.compile(
    r"^(?P<prefix>\d+\.\s.*?\s\|\s[^|]*\|\s)(?P<suffix>.*?\s+\(`(?P<doc_id>[^`]+)`\))$"
)
_PLACEMENT_FIELDS = ("topics", "routed_topics", "subtopics", "routed_subtopics")


def _placement_snapshot(items: Iterable[dict]) -> Dict[str, Tuple[Tuple[str, ...], ...]]:
    return {
        item["doc_id"]: tuple(tuple(item.get(field) or []) for field in _PLACEMENT_FIELDS)
        for item in items
    }


def _refresh_catalog_descriptions(catalog, descriptions: Dict[str, str]) -> None:
    data = json.loads(catalog.catalog_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("circulars"), list):
        raise ValueError(f"Unexpected catalog format at {catalog.catalog_path}")

    items = data["circulars"]
    before_placements = _placement_snapshot(items)
    remaining = set(descriptions)
    for item in items:
        doc_id = item.get("doc_id")
        if doc_id in descriptions:
            item["doc_description"] = descriptions[doc_id]
            remaining.discard(doc_id)
    if remaining:
        raise ValueError(f"Documents missing from catalog: {', '.join(sorted(remaining))}")
    if before_placements != _placement_snapshot(items):
        raise RuntimeError("Catalog topic or subtopic placements changed during summary refresh")

    partial = catalog.catalog_path.with_suffix(".json.part")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(catalog.catalog_path)


def _refresh_library_descriptions(catalog, doc_ids: Set[str]) -> int:
    library_dir = catalog.library_dir
    before_placements = read_placements(library_dir)
    entries = {entry.doc_id: entry for entry in catalog.load_catalog() if entry.doc_id in doc_ids}
    matched: Set[str] = set()
    updates = []

    for path in library_dir.rglob("agents.md"):
        original = path.read_bytes()
        text = original.decode("utf-8")
        rewritten: List[str] = []
        changed = False
        for line in text.splitlines(keepends=True):
            content = line.rstrip("\r\n")
            newline = line[len(content):]
            match = _CIRCULAR_LINE.match(content)
            if match and match.group("doc_id") in entries:
                doc_id = match.group("doc_id")
                content = (
                    match.group("prefix")
                    + one_line_summary(entries[doc_id])
                    + match.group("suffix")
                )
                matched.add(doc_id)
                changed = True
            rewritten.append(content + newline)
        if changed:
            updates.append((path, "".join(rewritten).encode("utf-8")))

    expected = doc_ids & set(before_placements)
    if expected != matched:
        missing = sorted(expected - matched)
        raise ValueError(f"Could not refresh library descriptions for: {', '.join(missing)}")

    for path, content in updates:
        partial = path.with_suffix(".md.part")
        partial.write_bytes(content)
        partial.replace(path)

    if read_placements(library_dir) != before_placements:
        raise RuntimeError("Library topic or subtopic placements changed during summary refresh")
    return len(matched)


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
        _refresh_catalog_descriptions(catalog, descriptions)
        updated_ids = set(descriptions)
        updated_guides = _refresh_library_descriptions(catalog, updated_ids)
        entries = catalog.load_catalog()
        index = load_term_index(catalog.output_dir, catalog.trees_dir, entries)
        print(
            f"Updated {len(updated_ids)} catalog descriptions, {updated_guides} library entries, "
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
