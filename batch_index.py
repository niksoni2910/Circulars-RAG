#!/usr/bin/env python3
"""
Batch Indexing Script for Circulars PageIndex RAG.

Indexes all circular PDFs in a folder into vectorless PageIndex hierarchical trees
and updates outputs/pageindex/catalog.json.

If <input-dir>/manifest.csv exists and --input-dir is not given, the catalog is
synced with it: new and revised circulars are indexed and withdrawn ones removed.

Usage:
    python batch_index.py --dry-run   # show what a sync would change
    python batch_index.py             # sync with circulars/manifest.csv
    python batch_index.py --input-dir test_files
    python batch_index.py --limit 10 --workers 4
    python batch_index.py --records 3785,666   # only these manifest ids
    python batch_index.py --no-llm   # Fast offline heuristic tree indexing
    python batch_index.py --retitle-sections   # name sections split off by page count
    python batch_index.py --place-subtopics    # place circulars of split topics in subtopics
"""

import argparse
import logging
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import create_pipeline, CircularsRAGPipeline
from pageindex_rag.ingestion.pdf_extractor import make_doc_id
from pageindex_rag.ingestion.manifest_sync import MANIFEST_NAME, plan_sync, reuse_tree
from pageindex_rag.catalog import extract_relationship_candidates
from pageindex_rag.library import topic_subtopics
from pageindex_rag.ingestion.summaries import page_range_nodes


def find_pdfs(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(folder.glob("*.pdf"))


def run_sync(pipeline: CircularsRAGPipeline, manifest: Path, args) -> int:
    catalog = pipeline.catalog
    plan = plan_sync(catalog, manifest, args.include_withdrawn, args.force)
    if args.records:
        wanted = {r.strip() for r in args.records.split(",") if r.strip()}
        plan.tasks = [t for t in plan.tasks if t.record_id in wanted]
    builds = [t for t in plan.tasks if t.action == "build"]
    others = [t for t in plan.tasks if t.action != "build"]
    if args.limit is not None:
        builds = builds[: args.limit]
    use_llm = not args.no_llm and pipeline.config.llm.is_configured
    mode = f"LLM ({pipeline.config.llm.effective_index_model})" if use_llm else "heuristic (offline)"

    print(f"Sync with    : {manifest}")
    print(f"Indexing mode: {mode}")
    print(f"Already up to date         : {plan.unchanged}")
    print(f"To index                   : {len(builds)}")
    print(f"To reuse or restore (no LLM): {len(others)}")
    print(f"Withdrawn, to remove       : {len(plan.withdrawn)}")
    for entry in plan.withdrawn:
        print(f"  - {entry.filename}")
    if plan.unmatched:
        print(f"Not in manifest, left as is: {len(plan.unmatched)}")
        for entry in plan.unmatched:
            print(f"  ? {entry.filename}")
    for pdf in plan.missing_files:
        print(f"  MISSING FILE {pdf}")
    for archive in plan.empty_archives:
        print(f"  NO PDF IN ZIP {archive}")

    if args.dry_run:
        for task in others + builds:
            print(f"  {task.action:7} {task.pdf.name}")
        print("Dry run: nothing was changed.")
        return 0

    if (plan.tasks or plan.withdrawn) and catalog.catalog_path.exists():
        shutil.copy2(catalog.catalog_path, catalog.catalog_path.with_suffix(".json.bak"))
    catalog.remove_documents(e.doc_id for e in plan.withdrawn)
    filled = catalog.fill_from_manifest(plan.year_labels, plan.archives)
    if filled:
        print(f"Financial year or zip download added from the manifest to {filled} catalog entries")

    lock = threading.Lock()

    def _apply(task) -> str:
        if task.action == "build":
            tree = pipeline.indexer.build_from_pdf(
                task.pdf,
                use_llm=use_llm,
                product=task.product,
            )
        elif task.action == "reuse":
            tree = reuse_tree(catalog, task)
        else:
            tree = catalog.load_document_tree(task.doc_id)
        tree.metadata.product = task.product
        # Used only when the circular's own number and date show no financial year.
        tree.metadata.financial_year = task.year_label
        tree.metadata.archive = task.archive
        # A newly built circular is placed in topics by reading the agents.md guides;
        # reused or restored ones keep the topics they had.
        routed = pipeline.place_topics(tree) if task.action == "build" and use_llm is not False else None
        subtopics = pipeline.place_subtopics(tree, routed) if routed else None
        with lock:
            catalog.save_document_tree(tree, routed_topics=routed, routed_subtopics=subtopics)
            # Old versions go only once the replacement is saved.
            catalog.remove_documents(task.old_doc_ids)
        return task.action

    failed = done = 0
    tasks = others + builds
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        futures = {pool.submit(_apply, t): t for t in tasks}
        for idx, future in enumerate(as_completed(futures), 1):
            name = futures[future].pdf.name
            try:
                print(f"[{idx}/{len(tasks)}] OK   {future.result():7} {name}")
                done += 1
            except Exception as exc:
                failed += 1
                print(f"[{idx}/{len(tasks)}] FAIL {name}: {exc}")

    status_updates = catalog.sync_rule_statuses_from_manifest(manifest)
    print(f"Rule registry statuses synced: {status_updates}")
    stats = pipeline.get_stats()
    print(f"\nAdded or updated: {done} | Removed (withdrawn): {len(plan.withdrawn)} | Failed: {failed}")
    print(f"Catalog total: {stats['total_indexed']} circulars ({stats['total_pages']} pages)")
    return 1 if failed or plan.missing_files or plan.empty_archives else 0


def add_topics(current: List[str], placed: List[str]) -> List[str]:
    """A circular's topics after placing it again: the ones it had, then any new ones.

    Placing again only adds topics. A changed guide makes the model reconsider every
    circular, and a topic dropped that way stops questions from finding a circular
    they found before.
    """
    return list(current) + [topic for topic in placed if topic not in current]


def place_all_topics(pipeline, fresh: bool = False) -> int:
    """Place every indexed circular in topics by reading the agents.md guides.

    The topics chosen are added to the ones a circular has; with fresh, they
    replace them.
    """
    if not pipeline.config.llm.is_configured:
        print("--place-topics needs the LLM (see .env).")
        return 1
    catalog = pipeline.catalog
    if catalog.catalog_path.exists():
        shutil.copy2(catalog.catalog_path, catalog.catalog_path.with_suffix(".json.bak"))
    entries = catalog.load_catalog()
    changed = 0
    for n, entry in enumerate(entries, 1):
        topics = pipeline.retriever.navigator.place(
            entry.product, entry.circular_number, entry.subject, entry.doc_description
        )
        print(f"[{n}/{len(entries)}] {entry.filename}: {'; '.join(topics) or 'no choice, topics kept'}")
        if topics and not fresh:
            topics = add_topics(entry.routed_topics, topics)
        if topics and topics != entry.routed_topics:
            entries[n - 1] = entry.model_copy(update={"routed_topics": topics})
            changed += 1
    catalog.save_catalog(entries)
    print(f"Topics changed for {changed} of {len(entries)} circulars "
          f"(previous catalog: {catalog.catalog_path.with_suffix('.json.bak').name}).")
    return 0


def place_all_subtopics(pipeline, fresh: bool = False) -> int:
    """Place every circular of a topic split into subtopics (topics.SUBTOPIC_KEYWORDS)
    in subtopics, by reading the topic's agents.md guide. Added to the subtopics a
    circular has; with fresh, they replace them."""
    if not pipeline.config.llm.is_configured:
        print("--place-subtopics needs the LLM (see .env).")
        return 1
    catalog = pipeline.catalog
    if catalog.catalog_path.exists():
        shutil.copy2(catalog.catalog_path, catalog.catalog_path.with_suffix(".json.bak"))
    entries = catalog.load_catalog()
    todo = [n for n, e in enumerate(entries) if any(topic_subtopics(t) for t in e.topics)]
    changed = 0
    for count, n in enumerate(todo, 1):
        entry = entries[n]
        placed = pipeline.retriever.navigator.place_subtopics(
            entry.product, entry.topics, entry.circular_number, entry.subject, entry.doc_description
        )
        print(f"[{count}/{len(todo)}] {entry.filename}: {'; '.join(placed) or 'no choice, subtopics kept'}")
        subtopics = placed if fresh else add_topics(entry.routed_subtopics, placed)
        if placed and subtopics != entry.routed_subtopics:
            entries[n] = entry.model_copy(update={"routed_subtopics": subtopics})
            changed += 1
    catalog.save_catalog(entries)
    print(f"Subtopics changed for {changed} of {len(todo)} circulars.")
    return 0


def retitle_all_sections(pipeline) -> int:
    """Give every section titled only by its page range ("Annexure B (pp. 8-12)") a title
    and summary from its pages (one LLM call each). Tree files are rewritten; the
    catalog and guides do not change."""
    if not pipeline.config.llm.is_configured:
        print("--retitle-sections needs the LLM (see .env).")
        return 1
    catalog = pipeline.catalog
    entries = catalog.load_catalog()
    total = 0
    for n, entry in enumerate(entries, 1):
        try:
            tree = catalog.load_document_tree(entry.doc_id)
        except (FileNotFoundError, ValueError):
            continue
        waiting = len(page_range_nodes(tree.structure))
        if not waiting:
            continue
        changed = pipeline.indexer.retitle_page_ranges(tree)
        if changed:
            catalog.write_tree(tree)
            total += changed
        print(f"[{n}/{len(entries)}] {entry.filename}: {changed} of {waiting} sections retitled")
    print(f"Sections retitled: {total}")
    return 0


def extract_all_relationships(pipeline) -> int:
    """Scan indexed circular preambles for provisional amendment/supersession candidates."""
    catalog = pipeline.catalog
    entries = catalog.load_catalog()
    if not entries:
        print("No indexed circulars found in catalog.")
        return 1
    entries_by_id = {e.doc_id: e for e in entries}

    def _trees():
        for entry in entries:
            try:
                yield catalog.load_document_tree(entry.doc_id)
            except (FileNotFoundError, ValueError):
                continue

    candidates = extract_relationship_candidates(_trees(), entries_by_id)
    changed = catalog.rule_registry.sync_provisional_relationships(candidates)
    print(
        f"Found {len(candidates)} provisional relationship candidate(s); "
        f"{changed} added or updated in {catalog.rule_registry.path}"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch index circular PDFs into PageIndex trees.")
    parser.add_argument("--input-dir", default=None, help="Folder of PDFs (default: from .env or 'circulars')")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: outputs/pageindex)")
    parser.add_argument("--limit", type=int, default=None, help="Max number of PDFs to process")
    parser.add_argument("--force", action="store_true", help="Re-index PDFs that already have a tree JSON")
    parser.add_argument("--no-llm", action="store_true", help="Build heuristic trees offline without LLM calls")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent indexing workers")
    parser.add_argument("--dry-run", action="store_true", help="Sync mode: show changes without making them")
    parser.add_argument("--include-withdrawn", action="store_true", help="Sync mode: keep withdrawn circulars searchable")
    parser.add_argument("--records", default=None,
                        help="Sync mode: index or restore only these manifest ids, e.g. 3785,666 "
                             "(withdrawn circulars are still removed)")
    parser.add_argument("--place-topics", action="store_true",
                        help="Place every indexed circular in topics by reading the library's "
                             "agents.md guides (one LLM call each), then exit. Topics are added "
                             "to the ones a circular has, never removed")
    parser.add_argument("--fresh-topics", action="store_true",
                        help="With --place-topics or --place-subtopics: replace each circular's "
                             "topics or subtopics instead of adding")
    parser.add_argument("--place-subtopics", action="store_true",
                        help="Place every circular of a topic that is split into subtopics in "
                             "subtopics by reading the topic's agents.md guide (one LLM call each), "
                             "then exit")
    parser.add_argument("--retitle-sections", action="store_true",
                        help="Give each section titled only by its page range a title and summary "
                             "from its pages (one LLM call each), then exit")
    parser.add_argument("--extract-relationships", action="store_true",
                        help="Scan indexed circular preambles for provisional amendment/supersession "
                             "candidates in rule_registry.json, then exit")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    pipeline = create_pipeline(input_dir=args.input_dir, output_dir=args.output_dir)
    if args.place_topics:
        sys.exit(place_all_topics(pipeline, fresh=args.fresh_topics))
    if args.place_subtopics:
        sys.exit(place_all_subtopics(pipeline, fresh=args.fresh_topics))
    if args.retitle_sections:
        sys.exit(retitle_all_sections(pipeline))
    if args.extract_relationships:
        sys.exit(extract_all_relationships(pipeline))
    input_folder = pipeline.config.input_dir
    if not input_folder.is_absolute():
        input_folder = PROJECT_ROOT / input_folder

    manifest = input_folder / MANIFEST_NAME
    if args.input_dir is None and manifest.exists():
        sys.exit(run_sync(pipeline, manifest, args))
    if args.dry_run or args.include_withdrawn or args.records:
        parser.error("--dry-run, --include-withdrawn and --records only apply when syncing with manifest.csv")

    pdfs = find_pdfs(input_folder)
    if not pdfs:
        print(f"No PDF files found in: {input_folder}")
        sys.exit(1)

    if args.limit is not None:
        pdfs = pdfs[: args.limit]

    use_llm = False if args.no_llm else None
    mode_label = "heuristic (offline)" if args.no_llm or not pipeline.config.llm.is_configured else f"LLM ({pipeline.config.llm.effective_index_model})"

    print("=" * 72)
    print("Circulars PageIndex Batch Indexer (Vectorless RAG)")
    print("=" * 72)
    print(f"Input folder : {input_folder}")
    print(f"Output folder: {pipeline.config.output_dir}")
    print(f"PDFs found   : {len(pdfs)}")
    print(f"Indexing mode: {mode_label}")
    print(f"Workers      : {args.workers}")
    print("=" * 72)

    start_all = time.time()
    catalog_lock = threading.Lock()
    succeeded = 0
    skipped = 0
    failed = 0

    def _process_one(pdf_path: Path) -> str:
        doc_id = make_doc_id(pdf_path)
        if not args.force and pipeline.catalog.has_document(doc_id):
            return "skipped"
        tree = pipeline.indexer.build_from_pdf(pdf_path, use_llm=use_llm)
        routed = pipeline.place_topics(tree) if use_llm is not False else None
        subtopics = pipeline.place_subtopics(tree, routed) if routed else None
        with catalog_lock:
            pipeline.catalog.save_document_tree(tree, routed_topics=routed, routed_subtopics=subtopics)
        return f"ok ({len(tree.pages)}p, {len(tree.structure)} root nodes)"

    if args.workers <= 1:
        for idx, pdf in enumerate(pdfs, 1):
            try:
                status = _process_one(pdf)
                if status == "skipped":
                    skipped += 1
                    print(f"[{idx}/{len(pdfs)}] SKIP {pdf.name}")
                else:
                    succeeded += 1
                    print(f"[{idx}/{len(pdfs)}] OK   {pdf.name} -> {status}")
            except Exception as exc:
                failed += 1
                print(f"[{idx}/{len(pdfs)}] FAIL {pdf.name}: {exc}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_process_one, pdf): pdf for pdf in pdfs}
            for idx, fut in enumerate(as_completed(futures), 1):
                pdf = futures[fut]
                try:
                    status = fut.result()
                    if status == "skipped":
                        skipped += 1
                        print(f"[{idx}/{len(pdfs)}] SKIP {pdf.name}")
                    else:
                        succeeded += 1
                        print(f"[{idx}/{len(pdfs)}] OK   {pdf.name} -> {status}")
                except Exception as exc:
                    failed += 1
                    print(f"[{idx}/{len(pdfs)}] FAIL {pdf.name}: {exc}")

    elapsed = time.time() - start_all
    stats = pipeline.get_stats()
    print("\n" + "=" * 72)
    print(f"Finished in {elapsed:.2f}s | Indexed: {succeeded} | Skipped: {skipped} | Failed: {failed}")
    print(f"Catalog total: {stats['total_indexed']} circulars ({stats['total_pages']} pages)")
    print(f"Catalog file : {stats['catalog_path']}")
    print("=" * 72)


if __name__ == "__main__":
    # A Windows console or pipe may use cp1252, which cannot print "₹".
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
