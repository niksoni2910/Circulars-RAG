#!/usr/bin/env python3
"""
Batch Indexing Script for Circulars PageIndex RAG.

Indexes all circular PDFs in a folder into vectorless PageIndex hierarchical trees
and updates outputs/pageindex/corpus_tree.json.

If <input-dir>/manifest.csv exists and --input-dir is not given, the catalog is
synced with it: new and revised circulars are indexed and withdrawn ones removed.

Usage:
    python batch_index.py --dry-run   # show what a sync would change
    python batch_index.py             # sync with circulars/manifest.csv
    python batch_index.py --input-dir test_files
    python batch_index.py --limit 10 --workers 4
    python batch_index.py --no-llm   # Fast offline heuristic tree indexing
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
from pageindex_rag.pdf_extractor import make_doc_id
from pageindex_rag.manifest_sync import MANIFEST_NAME, plan_sync, reuse_tree


def find_pdfs(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(folder.glob("*.pdf"))


def run_sync(pipeline: CircularsRAGPipeline, manifest: Path, args) -> int:
    catalog = pipeline.catalog
    plan = plan_sync(catalog, manifest, args.include_withdrawn, args.force)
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

    if args.dry_run:
        for task in others + builds:
            print(f"  {task.action:7} {task.pdf.name}")
        print("Dry run: nothing was changed.")
        return 0

    if (plan.tasks or plan.withdrawn) and catalog.corpus_tree_path.exists():
        shutil.copy2(catalog.corpus_tree_path, catalog.corpus_tree_path.with_suffix(".json.bak"))
    catalog.remove_documents(e.doc_id for e in plan.withdrawn)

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
        with lock:
            catalog.save_document_tree(tree)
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

    stats = pipeline.get_stats()
    print(f"\nAdded or updated: {done} | Removed (withdrawn): {len(plan.withdrawn)} | Failed: {failed}")
    print(f"Catalog total: {stats['total_indexed']} circulars ({stats['total_pages']} pages)")
    return 1 if failed or plan.missing_files else 0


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
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    pipeline = create_pipeline(input_dir=args.input_dir, output_dir=args.output_dir)
    input_folder = pipeline.config.input_dir
    if not input_folder.is_absolute():
        input_folder = PROJECT_ROOT / input_folder

    manifest = input_folder / MANIFEST_NAME
    if args.input_dir is None and manifest.exists():
        sys.exit(run_sync(pipeline, manifest, args))
    if args.dry_run or args.include_withdrawn:
        parser.error("--dry-run and --include-withdrawn only apply when syncing with manifest.csv")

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
        with catalog_lock:
            pipeline.catalog.save_document_tree(tree)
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
    print(f"Corpus tree  : {stats['corpus_tree_path']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
