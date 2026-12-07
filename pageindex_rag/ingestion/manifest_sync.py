"""Keep the PageIndex catalog in step with the downloader's circulars/manifest.csv.

- New or revised circulars are indexed.
- Withdrawn circulars are removed from the catalog, so queries cannot retrieve
  them. Their tree JSON stays on disk.
- Trees built earlier under a different filename are reused when the page text is
  identical, or nearly identical with a matching filename title (OCR of scanned
  pages varies slightly). This avoids duplicates and repeat LLM calls.
- Catalog entries that match nothing in the manifest are left untouched.
- A zip download is unpacked (see archives.py) and each PDF inside becomes a
  document of the same circular.
- The manifest's year label ("FY 25-26") is kept as a fallback financial year for
  documents whose own number and date show none (see financial_year.py).
"""

import csv
import re
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf

from .archives import belongs_to_archive, is_archive, unpack_pdfs
from ..catalog.store import PageIndexCatalog
from ..models import CatalogEntry, DocumentTree
from .pdf_extractor import extract_pdf_pages, make_doc_id
from ..library.topics import normalize_product

MANIFEST_NAME = "manifest.csv"
REVISION_SUFFIX = re.compile(r"(_rev[0-9a-f]{8})?\.pdf$", re.IGNORECASE)


@dataclass
class Task:
    """One circular that needs to be in the catalog."""

    record_id: str
    pdf: Path
    doc_id: str
    action: str  # "build", "restore" (tree exists) or "reuse" (same text)
    product: str = "upi"
    old_doc_ids: List[str] = field(default_factory=list)  # removed after success
    source_doc_id: str = ""  # tree to copy when action is "reuse"
    year_label: str = ""  # manifest year label, e.g. "FY 25-26"
    archive: str = ""  # zip download the PDF came from, if any


@dataclass
class SyncPlan:
    tasks: List[Task] = field(default_factory=list)
    withdrawn: List[CatalogEntry] = field(default_factory=list)  # to remove
    unchanged: int = 0
    missing_files: List[Path] = field(default_factory=list)
    unmatched: List[CatalogEntry] = field(default_factory=list)
    # Archives with no PDF inside, or that could not be read.
    empty_archives: List[Path] = field(default_factory=list)
    # Manifest year label of every document, by doc_id (see Task.year_label).
    year_labels: Dict[str, str] = field(default_factory=dict)
    # Zip download of every document unpacked from one, by doc_id.
    archives: Dict[str, str] = field(default_factory=dict)


def _belongs_to(filename: str, record_id: str, pdf: Path) -> bool:
    """True if filename is this record's downloaded file, or another revision of it."""
    stem = REVISION_SUFFIX.sub("", filename)
    return stem.endswith(f"_{record_id}") and stem[:12] == pdf.name[:12]


def _squash(texts) -> str:
    return re.sub(r"\s+", "", "".join(texts))


def _name_key(filename: str) -> str:
    stem = re.sub(r"(_\d+)?(_rev[0-9a-f]{8})?\.pdf$", "", filename, flags=re.IGNORECASE)
    stem = re.sub(r"\(withdrawn\)", "", stem, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", stem.lower())


def _same_document(entry: CatalogEntry, old_text: str, pdf: Path, text: str) -> bool:
    if old_text == text:
        return True
    old_name, name = _name_key(entry.filename), _name_key(pdf.name)
    # Circular numbers must agree, e.g. "Circular 15" is not "Circular 15A".
    number = r"^(?:upi)?(?:oc|circular)(?:no)?\d+[a-f]?"
    old_number, new_number = re.match(number, old_name), re.match(number, name)
    if not (old_number and new_number and old_number[0] == new_number[0]):
        return False
    if SequenceMatcher(None, old_name, name, autojunk=False).ratio() < 0.85:
        return False
    return SequenceMatcher(None, old_text, text, autojunk=False).ratio() >= 0.95


def _match_by_text(
    catalog: PageIndexCatalog, entries: List[CatalogEntry], files: Dict[str, Path]
) -> Dict[str, CatalogEntry]:
    """Return {record_id: entry} for entries whose page text equals a manifest PDF."""
    wanted = []
    for entry in entries:
        if catalog.has_document(entry.doc_id):
            tree = catalog.load_document_tree(entry.doc_id)
            text = _squash(p.text for p in tree.pages)
            if text:
                wanted.append((entry, len(tree.pages), text))
    matches: Dict[str, CatalogEntry] = {}
    if not wanted:
        return matches
    print(f"Matching {len(wanted)} earlier catalog entries to downloaded PDFs by text...")
    page_counts = {count for _, count, _ in wanted}
    for record_id, pdf in files.items():
        try:
            with pymupdf.open(str(pdf)) as doc:
                count = doc.page_count
            if count not in page_counts or not any(c == count for _, c, _ in wanted):
                continue
            text = _squash(p.text for p in extract_pdf_pages(pdf)[0])
        except Exception as exc:
            print(f"  Could not read {pdf.name}: {exc}")
            continue
        for item in wanted:
            if item[1] == count and _same_document(item[0], item[2], pdf, text):
                matches[record_id] = item[0]
                wanted.remove(item)
                break
        if not wanted:
            break
    return matches


def unpacked_dir(catalog: PageIndexCatalog) -> Path:
    """Where PDFs from zip downloads are written."""
    return catalog.output_dir / "unpacked"


def plan_sync(
    catalog: PageIndexCatalog,
    manifest_path: Path,
    include_withdrawn: bool = False,
    force: bool = False,
) -> SyncPlan:
    """Work out what has to change. Changes nothing except unpacking zip downloads."""
    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stored = [p for p in (catalog.catalog_path, catalog.legacy_corpus_tree_path)
              if p.exists() and p.stat().st_size > 2]
    if stored and not catalog.load_catalog():
        # Saving over an unreadable catalog would wipe it.
        raise RuntimeError(f"Cannot read {stored[0]}; fix or restore it first.")

    base = manifest_path.parent.parent  # manifest paths are relative to this
    # The older manifest has "category" and one row per tab; the most specific wins.
    rank = {"current": 0, "consolidated": 1, "withdrawn": 2}
    records: Dict[str, Tuple[Path, str, str]] = {}
    year_labels: Dict[str, str] = {}
    for row in sorted(rows, key=lambda r: rank.get(r.get("status") or r.get("category"), 0)):
        status = row.get("status") or row.get("category")
        product = normalize_product(row.get("product") or "upi")
        records[row["id"]] = (base / row["file"], status, product)
        year_labels[row["id"]] = (row.get("year_label") or "").strip()
    entries = {e.doc_id: e for e in catalog.load_catalog()}

    # The PDFs of each circular: the download itself, or the PDFs in a zip download.
    plan = SyncPlan()
    pdfs_of: Dict[str, List[Path]] = {}
    for record_id, (path, status, _) in records.items():
        if not is_archive(path):
            pdfs_of[record_id] = [path]
        elif (status == "withdrawn" and not include_withdrawn) or not path.is_file():
            pdfs_of[record_id] = []
        else:
            try:
                pdfs_of[record_id] = unpack_pdfs(path, unpacked_dir(catalog))
            except Exception as exc:  # a damaged download should not stop the sync
                print(f"  Could not unpack {path.name}: {exc}")
                pdfs_of[record_id] = []
            if not pdfs_of[record_id]:
                plan.empty_archives.append(path)
        for pdf in pdfs_of[record_id]:
            plan.year_labels[make_doc_id(pdf)] = year_labels[record_id]
            if is_archive(path):
                plan.archives[make_doc_id(pdf)] = path.name

    # Which catalog entries belong to which circular?
    owned: Dict[str, List[CatalogEntry]] = {}
    claimed = set()
    for record_id, (path, _, _) in records.items():
        ids = {make_doc_id(path)} | {make_doc_id(pdf) for pdf in pdfs_of[record_id]}
        for entry in entries.values():
            if (
                entry.doc_id in ids
                or (is_archive(path) and belongs_to_archive(entry.filename, path))
                or (not is_archive(path) and _belongs_to(entry.filename, record_id, path))
            ):
                owned.setdefault(record_id, []).append(entry)
                claimed.add(entry.doc_id)

    leftovers = [e for e in entries.values() if e.doc_id not in claimed]
    # PDFs that already have their own tree need no match (and no repeat OCR).
    candidates = {
        i: pdf for i, (pdf, _, _) in records.items()
        if not is_archive(pdf) and pdf.is_file() and not catalog.has_document(make_doc_id(pdf))
    }
    text_matches = _match_by_text(catalog, leftovers, candidates)
    for record_id, entry in text_matches.items():
        owned.setdefault(record_id, []).append(entry)
        claimed.add(entry.doc_id)

    plan.unmatched = [e for e in entries.values() if e.doc_id not in claimed]
    for record_id, (path, status, product) in records.items():
        mine = owned.get(record_id, [])
        if status == "withdrawn" and not include_withdrawn:
            plan.withdrawn.extend(mine)
            continue
        if not path.is_file():
            plan.missing_files.append(path)
            continue
        current = {make_doc_id(pdf) for pdf in pdfs_of[record_id]}
        # Entries this circular no longer has, e.g. an earlier revision, or the
        # empty entry once made for a zip download. Removed after a success.
        old = [e.doc_id for e in mine if e.doc_id not in current]
        label = year_labels[record_id]
        for pdf in pdfs_of[record_id]:
            doc_id = make_doc_id(pdf)
            task = Task(record_id, pdf, doc_id, "build", product=product, old_doc_ids=old,
                        year_label=label, archive=path.name if is_archive(path) else "")
            if not force and catalog.has_document(doc_id):
                if doc_id in entries and not old and entries[doc_id].product == product:
                    plan.unchanged += 1
                    continue
                task.action = "restore"
            elif not force and record_id in text_matches:
                task.action = "reuse"
                task.source_doc_id = text_matches[record_id].doc_id
            plan.tasks.append(task)
    return plan


def reuse_tree(catalog: PageIndexCatalog, task: Task) -> DocumentTree:
    """Copy an existing tree under the new document ID and filename."""
    tree = catalog.load_document_tree(task.source_doc_id)
    tree.metadata.doc_id = task.doc_id
    tree.metadata.filename = task.pdf.name
    return tree
