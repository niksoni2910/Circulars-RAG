"""Reading and writing the catalog and the document trees."""

import logging
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Optional

from ..common import financial_year as fy
from ..config import PROJECT_ROOT
from ..library.guide_format import product_topics, read_placements
from ..library.guide_writer import write_library
from ..models import DocumentTree, CatalogEntry
from .rule_registry import RuleRegistry
from ..library.topics import (
    classify_subtopics,
    classify_topics,
    infer_product,
    normalize_product,
    sort_topics,
    topic_subtopics,
)
from .labels import archive_circular, guide_label, has_own_number
from .linking import link_addenda, link_series

logger = logging.getLogger(__name__)


# Version 4 added CatalogEntry.outline. Version 5 added CatalogEntry.financial_year
# and groups the corpus tree by financial year instead of calendar year. Version 6
# added CatalogEntry.archive and attached_to. Version 7 added routed_topics and groups
# the corpus tree by product, then topic, then financial year. Version 8 dropped
# CatalogEntry.outline, related_doc_ids, references and tree_file, which nothing read.
# Version 9 stores a flat list in catalog.json, one entry per circular, in place of
# corpus_tree.json: the grouping by product, topic and financial year is shown by the
# agents.md guides, and nothing read it from the corpus tree. Version 10 added
# CatalogEntry.linked_doc_ids (addendum links, see link_addenda). Version 11 added
# series_doc_ids (yearly reissues, see link_series), subtopics and routed_subtopics.
CATALOG_SCHEMA_VERSION = 11


def entry_subtopics(entry: CatalogEntry, topics: List[str]) -> List[str]:
    """Subtopics of an entry in each of its topics that is split into subtopics: the
    ones placed from the topic's guide (routed_subtopics), else by keywords."""
    found: List[str] = []
    for topic in topics:
        labels = topic_subtopics(topic)
        if not labels:
            continue
        routed = [s for s in labels if s in entry.routed_subtopics]
        found += routed or classify_subtopics(topic, entry.subject, entry.doc_description, entry.filename)
    return found


class PageIndexCatalog:
    """Manage document trees, the catalog of every indexed circular (catalog.json),
    and the library of agents.md guides written from it (library.py)."""

    def __init__(self, output_dir: Path, library_dir: Optional[Path] = None):
        self.output_dir = Path(output_dir)
        self.trees_dir = self.output_dir / "trees"
        self.catalog_path = self.output_dir / "catalog.json"
        self.rule_registry = RuleRegistry(self.output_dir / "rule_registry.json")
        # Where versions 2 to 8 kept the catalog; read once when catalog.json is missing.
        self.legacy_corpus_tree_path = self.output_dir / "corpus_tree.json"
        # The project's own index uses the library/ folder at the project root. Any
        # other output folder (a trial run, a test) keeps its guides to itself, so
        # its partial catalog cannot overwrite the project's library.
        if library_dir is None:
            default_output = PROJECT_ROOT / "outputs" / "pageindex"
            is_default = self.output_dir.resolve() == default_output.resolve()
            library_dir = PROJECT_ROOT / "library" if is_default else self.output_dir / "library"
        self.library_dir = Path(library_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trees_dir.mkdir(parents=True, exist_ok=True)

    def write_tree(self, tree: DocumentTree) -> Path:
        """Save a tree file only, leaving the catalog as it is (for changes to a tree's
        section titles and summaries)."""
        tree_path = self.trees_dir / f"{tree.metadata.doc_id}_tree.json"
        partial = tree_path.with_suffix(".json.part")
        partial.write_text(tree.model_dump_json(indent=2), encoding="utf-8")
        partial.replace(tree_path)
        return tree_path

    def save_document_tree(
        self,
        tree: DocumentTree,
        routed_topics: Optional[List[str]] = None,
        routed_subtopics: Optional[List[str]] = None,
    ) -> Path:
        """Save one PageIndex tree and add or update its catalog entry.

        routed_topics and routed_subtopics: chosen from the agents.md guides
        (library.py). None keeps what an earlier indexing run chose for this circular.
        """
        tree.metadata.product = normalize_product(
            tree.metadata.product or infer_product(tree.metadata.filename)
        )
        meta = tree.metadata
        # A financial year already set (for example the manifest's year label) is
        # used only when the circular's number and date show none.
        meta.financial_year = fy.resolve(
            meta.circular_number, meta.date, [meta.financial_year, meta.filename, meta.subject]
        )
        tree_path = self.trees_dir / f"{tree.metadata.doc_id}_tree.json"
        tree_path.write_text(tree.model_dump_json(indent=2), encoding="utf-8")

        entry = CatalogEntry(
            doc_id=tree.metadata.doc_id,
            filename=tree.metadata.filename,
            product=normalize_product(tree.metadata.product),
            circular_number=tree.metadata.circular_number,
            date=tree.metadata.date,
            financial_year=tree.metadata.financial_year,
            archive=tree.metadata.archive,
            subject=tree.metadata.subject,
            topics=classify_topics(
                tree.metadata.subject,
                tree.metadata.doc_description,
                tree.metadata.filename,
                product=tree.metadata.product,
            ),
            page_count=tree.metadata.page_count,
            doc_description=tree.metadata.doc_description,
            indexing_mode=tree.indexing_mode,
            ocr_page_count=tree.metadata.ocr_page_count,
            table_count=tree.metadata.table_count,
            flagged_pages=list(tree.metadata.flagged_pages),
        )

        entries = {e.doc_id: e for e in self.load_catalog()}
        # Indexing again only adds topics: those of the catalog entry, or of the
        # library when the catalog has none, are kept along with any new ones.
        previous = entries.get(entry.doc_id)
        kept_topics = previous.routed_topics if previous else []
        kept_subtopics = previous.routed_subtopics if previous else []
        if not kept_topics:
            kept_topics, kept_subtopics = read_placements(self.library_dir).get(entry.doc_id, ([], []))
        entry = entry.model_copy(update={
            "routed_topics": list(dict.fromkeys([*kept_topics, *(routed_topics or [])])),
            "routed_subtopics": list(dict.fromkeys([*kept_subtopics, *(routed_subtopics or [])])),
        })
        entries[entry.doc_id] = entry
        self.save_catalog(list(entries.values()))
        return tree_path

    @staticmethod
    def _read_json(path: Path, attempts: int = 3):
        """Read a JSON file, retrying briefly if the read fails.

        A read failed once during an evaluation run while the file was unchanged
        (on Windows another process, such as a virus scanner, can hold a newly
        written file for a moment). Without a retry, every later question saw
        an empty catalog.
        """
        for attempt in range(1, attempts + 1):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                if attempt == attempts:
                    raise
                logger.warning("Reading %s failed (%s); retrying", path.name, exc)
                time.sleep(0.2 * attempt)
        raise AssertionError("unreachable")

    def load_document_tree(self, doc_id: str) -> DocumentTree:
        tree_path = self.trees_dir / f"{doc_id}_tree.json"
        if not tree_path.exists():
            raise FileNotFoundError(f"PageIndex tree not found for doc_id='{doc_id}' at {tree_path}")
        return DocumentTree.model_validate_json(tree_path.read_text(encoding="utf-8"))

    def has_document(self, doc_id: str) -> bool:
        tree_path = self.trees_dir / f"{doc_id}_tree.json"
        if not tree_path.exists() or tree_path.stat().st_size == 0:
            return False
        try:
            DocumentTree.model_validate_json(tree_path.read_text(encoding="utf-8"))
            return True
        except Exception as exc:
            logger.warning("Ignoring invalid PageIndex tree '%s': %s", tree_path, exc)
            return False

    def load_catalog(self) -> List[CatalogEntry]:
        """Every indexed circular, one entry each, from catalog.json.

        Older layouts are read and saved in the current one (no LLM calls;
        _enrich_entries fills what older versions lacked): catalog.json holding a
        bare list (version 1), and corpus_tree.json (versions 2 to 8) when
        catalog.json is missing. corpus_tree.json is left on disk.
        """
        if self.catalog_path.exists():
            path = self.catalog_path
        elif self.legacy_corpus_tree_path.exists():
            path = self.legacy_corpus_tree_path
        else:
            return []
        try:
            raw = self._read_json(path)
            if isinstance(raw, list):
                items, version = raw, None
            elif "circulars" in raw:
                items, version = raw["circulars"], raw.get("schema_version")
            else:
                items, version = list(self._tree_leaves(raw)), None
            entries_by_id: Dict[str, CatalogEntry] = {}
            for item in items:
                entry = CatalogEntry.model_validate(item)
                entries_by_id.setdefault(entry.doc_id, entry)
            entries = self._enrich_entries(list(entries_by_id.values()))
        except Exception as exc:
            logger.warning("Failed to read %s (%s).", path.name, exc)
            return []
        if path != self.catalog_path or version != CATALOG_SCHEMA_VERSION:
            self.save_catalog(entries)
        return entries

    @staticmethod
    def _tree_leaves(node: dict):
        """Entry metadata of the document leaves of a version 2 to 8 corpus tree; a
        circular in two topics is a leaf twice."""
        if node.get("node_type") == "document" and isinstance(node.get("metadata"), dict):
            yield node["metadata"]
            return
        for child in node.get("children", []):
            if isinstance(child, dict):
                yield from PageIndexCatalog._tree_leaves(child)

    def fill_from_manifest(self, year_labels: Dict[str, str], archives: Dict[str, str]) -> int:
        """Add what the manifest knows to entries indexed before it was recorded.

        year_labels: the manifest's year label by doc_id ("FY 25-26"), used only for
        undated entries. archives: the zip download by doc_id. Returns how many
        entries changed.
        """
        entries = self.load_catalog()
        changed = 0
        for i, entry in enumerate(entries):
            update = {}
            if entry.financial_year == fy.UNDATED and year_labels.get(entry.doc_id):
                found = fy.resolve(fallbacks=[year_labels[entry.doc_id]])
                if found != fy.UNDATED:
                    update["financial_year"] = found
            if not entry.archive and archives.get(entry.doc_id):
                update["archive"] = archives[entry.doc_id]
            if update:
                entries[i] = entry.model_copy(update=update)
                changed += 1
        if changed:
            self.save_catalog(entries)
        return changed

    def save_catalog(self, entries: List[CatalogEntry]) -> None:
        """Save every entry, one per circular, newest financial year first, to
        catalog.json, and rewrite the library's agents.md guides from them."""
        entries = self._enrich_entries(entries)
        sorted_entries = sorted(
            entries, key=lambda e: (fy.sort_key(e.financial_year), e.filename.lower()), reverse=True
        )
        payload = {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "circulars": [entry.model_dump() for entry in sorted_entries],
        }
        partial = self.catalog_path.with_suffix(".json.part")
        partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        partial.replace(self.catalog_path)
        try:
            write_library(self.library_dir, sorted_entries, guide_label)
        except OSError as exc:
            logger.warning("Could not write the agents.md library (%s)", exc)

    def remove_documents(self, doc_ids) -> None:
        """Remove entries from the catalog; keep per-document files."""
        drop = set(doc_ids)
        if drop:
            self.save_catalog([e for e in self.load_catalog() if e.doc_id not in drop])

    def rule_context(self, circular_ids: List[str]) -> Dict[str, object]:
        """Return registry relationships and statuses relevant to selected entries."""
        return self.rule_registry.context_for(circular_ids)

    def sync_rule_statuses_from_manifest(self, manifest_path: Path) -> int:
        """Mirror explicit manifest categories into the registry; infer no rule links."""
        from ..ingestion.pdf_extractor import make_doc_id

        status_map = {
            "current": "active",
            "consolidated": "consolidated",
            "withdrawn": "withdrawn",
        }
        statuses = []
        with Path(manifest_path).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                raw_status = (row.get("status") or row.get("category") or "").strip().lower()
                status = status_map.get(raw_status)
                file_path = (row.get("file") or "").strip()
                if not status or not file_path:
                    continue
                circular_id = make_doc_id(Path(file_path))
                evidence_source = f"manifest:{Path(manifest_path).name}#id={row.get('id', '')}"
                statuses.append({
                    "circular_id": circular_id,
                    "status": status,
                    "verification_status": "verified",
                    "evidence_source": evidence_source,
                    "evidence_filename": Path(file_path).name,
                    "evidence_summary": f"NPCI downloader manifest category: {raw_status}",
                })
        return self.rule_registry.sync_statuses(statuses)

    @classmethod
    def _enrich_entries(cls, entries: List[CatalogEntry]) -> List[CatalogEntry]:
        """Set each entry's product, topics, subtopics and financial year, attach
        annexures to their circular, link addenda to the circulars they amend, and
        link the years of yearly documents."""
        entries = cls._attach_to_archive_circulars(entries)
        enriched = []
        for entry in entries:
            product = normalize_product(entry.product or infer_product(entry.filename))
            # Topics placed from the agents.md guides win over the keyword lists.
            routed = [t for t in entry.routed_topics if t in product_topics(product)]
            topics = sort_topics(routed) if routed else classify_topics(
                entry.subject,
                entry.doc_description,
                entry.filename,
                product=product,
            )
            enriched.append(
                entry.model_copy(update={
                    "product": product,
                    "topics": topics,
                    "subtopics": entry_subtopics(entry, topics),
                    "financial_year": fy.resolve(
                        entry.circular_number,
                        entry.date,
                        [entry.financial_year, entry.filename, entry.subject],
                    ),
                })
            )

        links = link_addenda(enriched)
        series = link_series(enriched)
        return [
            e.model_copy(update={"linked_doc_ids": links.get(e.doc_id, []), "series_doc_ids": series.get(e.doc_id, [])})
            for e in enriched
        ]

    @staticmethod
    def _attach_to_archive_circulars(entries: List[CatalogEntry]) -> List[CatalogEntry]:
        """Attach each PDF of a zip download that has no circular number of its own to
        the zip's circular (see archive_circular). It takes the circular's date when
        it has none, and so its financial year."""
        by_archive: Dict[str, List[CatalogEntry]] = defaultdict(list)
        for entry in entries:
            if entry.archive:
                by_archive[entry.archive].append(entry)
        parents = {name: archive_circular(group) for name, group in by_archive.items()}

        result = []
        for entry in entries:
            update = {"attached_to": "", "attached_to_doc_id": ""}
            parent = parents.get(entry.archive) if entry.archive else None
            if parent and parent.doc_id != entry.doc_id and not has_own_number(entry.circular_number):
                update = {"attached_to": parent.circular_number, "attached_to_doc_id": parent.doc_id}
                if not re.search(r"\d", entry.date or "") and parent.date:
                    update["date"] = parent.date
            result.append(entry.model_copy(update=update))
        return result
