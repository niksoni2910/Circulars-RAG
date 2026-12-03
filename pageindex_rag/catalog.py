"""Corpus-level PageIndex tree and per-document tree storage."""

import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Optional

from . import financial_year as fy
from .archives import name_inside
from .circular_ids import circular_keys
from .library import product_topics, write_library
from .models import DocumentTree, CatalogEntry
from .topics import classify_topics, infer_product, normalize_product, sort_topics

logger = logging.getLogger(__name__)


# Version 4 added CatalogEntry.outline. Version 5 added CatalogEntry.financial_year
# and groups the corpus tree by financial year instead of calendar year. Version 6
# added CatalogEntry.archive and attached_to. Version 7 added routed_topics and groups
# the corpus tree by product, then topic, then financial year. Version 8 dropped
# CatalogEntry.outline, related_doc_ids, references and tree_file, which nothing read.
CATALOG_SCHEMA_VERSION = 8
# A circular in a zip is the zip's own circular when at least this share of the
# words and numbers of its circular number appear in the download name.
ARCHIVE_NUMBER_MATCH = 0.75


def has_own_number(circular_number: str) -> bool:
    """False for "", "N/A", "Not Specified" and other values without a digit."""
    return bool(re.search(r"\d", circular_number or ""))


def entry_circular_keys(entry: CatalogEntry) -> set:
    """Circular-number keys of an entry: its own number, its file name, and the
    circular it is attached to (see circular_ids.py)."""
    return (
        circular_keys(entry.circular_number)
        | circular_keys(entry.filename)
        | circular_keys(entry.attached_to)
    )


def citation_label(entry: CatalogEntry) -> str:
    """How a document is named in answers and citations.

    A PDF attached to a circular is named with both, e.g. "Annexure C - Claim
    form 2019-20 (attached to NPCI/2019-20/RuPay/003)", so its page numbers are
    not read as pages of the circular itself.
    """
    if entry.attached_to:
        return f"{name_inside(entry.filename, entry.archive)} (attached to {entry.attached_to})"
    return entry.circular_number


def guide_label(entry: CatalogEntry) -> str:
    """How a circular is listed in the agents.md guides: its citation label, or its
    file name when it has no number of its own."""
    if entry.attached_to or has_own_number(entry.circular_number):
        return citation_label(entry)
    return entry.filename


def _identity_tokens(text: str) -> set:
    """Words and numbers, split at letter-digit boundaries, numbers without leading zeros."""
    tokens = re.findall(r"[a-z]+|\d+", (text or "").lower())
    return {str(int(t)) if t.isdigit() else t for t in tokens}


def archive_circular(entries: List[CatalogEntry]) -> Optional[CatalogEntry]:
    """The circular a zip download was published as, among the PDFs unpacked from it.

    It is the PDF whose circular number best matches the download name: zip 667,
    "... NPCI - 2019-20 - RuPay - 003 - RuPay Insurance Program FY 2019-20 ...",
    holds NPCI/2019-20/RuPay/003 and also an older circular, RuPay/2018-19/003.
    None when no number matches well or two match equally.
    """
    if not entries:
        return None
    download = _identity_tokens(Path(entries[0].archive).stem)
    scored = []
    for entry in entries:
        if has_own_number(entry.circular_number):
            number = _identity_tokens(entry.circular_number)
            scored.append((len(number & download) / len(number), entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < ARCHIVE_NUMBER_MATCH:
        return None
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return None
    return scored[0][1]


class PageIndexCatalog:
    """Manage document trees, a corpus tree grouped by product, topic and financial
    year, and the library of agents.md guides written from it (library.py)."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.trees_dir = self.output_dir / "trees"
        self.corpus_tree_path = self.output_dir / "corpus_tree.json"
        # Kept as a compatibility alias for callers that display the index path.
        self.catalog_path = self.corpus_tree_path
        self.legacy_catalog_path = self.output_dir / "catalog.json"
        self.library_dir = self.output_dir / "library"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trees_dir.mkdir(parents=True, exist_ok=True)

    def save_document_tree(self, tree: DocumentTree, routed_topics: Optional[List[str]] = None) -> Path:
        """Save one PageIndex tree and update the corpus-level tree.

        routed_topics: topics chosen from the agents.md guides (library.py). None
        keeps the topics an earlier indexing run chose for this circular.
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
        )

        entries = {e.doc_id: e for e in self.load_catalog()}
        if routed_topics is None and entry.doc_id in entries:
            routed_topics = entries[entry.doc_id].routed_topics
        entry = entry.model_copy(update={"routed_topics": list(routed_topics or [])})
        entries[entry.doc_id] = entry
        self.save_catalog(list(entries.values()))
        return tree_path

    def _read_corpus_tree(self, attempts: int = 3) -> dict:
        """Read corpus_tree.json, retrying briefly if the read fails.

        A read failed once during an evaluation run while the file was unchanged
        (on Windows another process, such as a virus scanner, can hold a newly
        written file for a moment). Without a retry, every later question saw
        an empty catalog.
        """
        for attempt in range(1, attempts + 1):
            try:
                return json.loads(self.corpus_tree_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                if attempt == attempts:
                    raise
                logger.warning("Reading %s failed (%s); retrying", self.corpus_tree_path.name, exc)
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
        """Flatten document leaves from the corpus tree.

        Older installations are migrated from catalog.json on first read.
        """
        if not self.corpus_tree_path.exists():
            if not self.legacy_catalog_path.exists():
                return []
            try:
                raw = json.loads(self.legacy_catalog_path.read_text(encoding="utf-8"))
                entries = self._enrich_entries(
                    [CatalogEntry.model_validate(item) for item in raw]
                )
                self.save_catalog(entries)
                return entries
            except Exception as exc:
                logger.warning("Failed to migrate legacy catalog.json (%s).", exc)
                return []

        try:
            root = self._read_corpus_tree()
            entries_by_id: Dict[str, CatalogEntry] = {}

            def collect(node: dict) -> None:
                if node.get("node_type") == "document" and isinstance(node.get("metadata"), dict):
                    entry = CatalogEntry.model_validate(node["metadata"])
                    entries_by_id.setdefault(entry.doc_id, entry)
                    return
                for child in node.get("children", []):
                    if isinstance(child, dict):
                        collect(child)

            collect(root)
            entries = self._enrich_entries(list(entries_by_id.values()))
            if root.get("schema_version") != CATALOG_SCHEMA_VERSION and (entries or not root.get("children")):
                # An older layout is regrouped from the metadata already stored
                # (no LLM calls); _enrich_entries fills what older versions lacked.
                self.save_catalog(entries)
            # A prior interrupted migration may have left the old file behind.
            if self.legacy_catalog_path.exists():
                self.legacy_catalog_path.unlink()
            return entries
        except Exception as exc:
            logger.warning("Failed to read corpus tree (%s).", exc)
            return []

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
        """Persist document metadata grouped by product, topic and financial year,
        and rewrite the library's agents.md guides from it."""
        entries = self._enrich_entries(entries)
        sorted_entries = sorted(
            entries, key=lambda e: (fy.sort_key(e.financial_year), e.filename.lower()), reverse=True
        )
        grouped: Dict[str, Dict[str, Dict[str, List[CatalogEntry]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        for entry in sorted_entries:
            for topic in entry.topics:
                grouped[entry.product][topic][entry.financial_year].append(entry)

        children = []
        for product in sorted(grouped, key=lambda p: (p != "upi", p)):
            order = {topic: n for n, topic in enumerate(product_topics(product))}
            topic_groups = []
            for topic in sorted(grouped[product], key=lambda t: (order.get(t, len(order)), t.lower())):
                years = grouped[product][topic]
                topic_docs = [entry for docs in years.values() for entry in docs]
                year_groups = [
                    {
                        "node_id": f"fy-{product}-{self._slug(topic)}-{self._slug(year)}",
                        "node_type": "financial_year_group",
                        "title": fy.title(year),
                        "financial_year": year,
                        "summary": f"{len(years[year])} circulars.",
                        "children": [
                            {
                                "node_id": f"{entry.doc_id}-{self._slug(topic)}",
                                "node_type": "document",
                                "title": entry.subject or entry.filename,
                                "summary": self._entry_summary(entry),
                                "metadata": entry.model_dump(),
                            }
                            for entry in sorted(years[year], key=lambda e: e.filename.lower())
                        ],
                    }
                    for year in sorted(years, key=fy.sort_key, reverse=True)
                ]
                topic_groups.append({
                    "node_id": f"topic-{product}-{self._slug(topic)}",
                    "node_type": "topic_group",
                    "title": topic,
                    "summary": f"{len(topic_docs)} circulars. "
                    + " ".join(self._entry_summary(e) for e in topic_docs)[:3000],
                    "children": year_groups,
                })
            product_docs = {e.doc_id for e in sorted_entries if e.product == product}
            children.append({
                "node_id": f"product-{product}",
                "node_type": "product_group",
                "title": f"{'RuPay' if product == 'rupay' else product.upper()} circulars",
                "product": product,
                "summary": f"{len(product_docs)} circulars in {len(topic_groups)} topics.",
                "children": topic_groups,
            })

        payload = {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "node_id": "root",
            "node_type": "corpus_root",
            "title": self._catalog_title(sorted_entries),
            "summary": f"{len(sorted_entries)} circulars organized by product, then topic, then "
            "financial year (April to March).",
            "children": children,
        }
        partial = self.corpus_tree_path.with_suffix(".json.part")
        partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        partial.replace(self.corpus_tree_path)

        # Remove the old flat file only after the replacement is safely written.
        if self.legacy_catalog_path.exists():
            self.legacy_catalog_path.unlink()
        try:
            write_library(self.library_dir, sorted_entries, guide_label)
        except OSError as exc:
            logger.warning("Could not write the agents.md library (%s)", exc)

    def remove_documents(self, doc_ids) -> None:
        """Remove document leaves from the corpus tree; keep per-document files."""
        drop = set(doc_ids)
        if drop:
            self.save_catalog([e for e in self.load_catalog() if e.doc_id not in drop])

    @classmethod
    def _enrich_entries(cls, entries: List[CatalogEntry]) -> List[CatalogEntry]:
        """Set each entry's product, topics and financial year, and attach annexures
        to their circular."""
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
                    "financial_year": fy.resolve(
                        entry.circular_number,
                        entry.date,
                        [entry.financial_year, entry.filename, entry.subject],
                    ),
                })
            )

        return enriched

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

    @staticmethod
    def _slug(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")

    @staticmethod
    def _catalog_title(entries: List[CatalogEntry]) -> str:
        products = {entry.product for entry in entries}
        if products == {"rupay"}:
            return "NPCI RuPay Circulars"
        if "rupay" in products:
            return "NPCI UPI and RuPay Circulars"
        return "NPCI UPI Circulars"

    @staticmethod
    def _entry_summary(entry: CatalogEntry) -> str:
        """Build a short routing summary from the subject and indexed description."""
        subject = (entry.subject or entry.filename or "").replace("\n", " ").strip()
        description = (entry.doc_description or "").replace("\n", " ").strip()
        text = f"{subject}. {description}" if subject and description else subject or description
        text = re.sub(r"\s+", " ", text)
        if len(text) <= 320:
            return text
        clipped = text[:320]
        return clipped.rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
