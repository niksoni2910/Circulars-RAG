#!/usr/bin/env python3
"""
Batch Indexing Script for Circulars PageIndex RAG.

Indexes all circular PDFs in a folder into vectorless PageIndex hierarchical trees
and updates outputs/pageindex/catalog.json.

Usage:
    python batch_index.py
    python batch_index.py --input-dir test_files
    python batch_index.py --limit 10 --workers 4
    python batch_index.py --no-llm   # Fast offline heuristic tree indexing
"""

import argparse
import logging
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


def find_pdfs(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(folder.glob("*.pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch index circular PDFs into PageIndex trees.")
    parser.add_argument("--input-dir", default=None, help="Folder of PDFs (default: from .env or 'circulars')")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: outputs/pageindex)")
    parser.add_argument("--limit", type=int, default=None, help="Max number of PDFs to process")
    parser.add_argument("--force", action="store_true", help="Re-index PDFs that already have a tree JSON")
    parser.add_argument("--no-llm", action="store_true", help="Build heuristic trees offline without LLM calls")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent indexing workers")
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
    print(f"Catalog file : {stats['catalog_path']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
