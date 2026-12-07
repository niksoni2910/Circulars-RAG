"""The catalog of indexed circulars (catalog.json) and per-document tree storage."""

import csv
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Optional

from . import financial_year as fy
from .archives import name_inside
from .circular_ids import circular_keys, first_circular_key, split_key
from .config import PROJECT_ROOT
from .library import product_topics, read_placements, write_library
from .models import DocumentTree, CatalogEntry
from .rule_registry import RuleRegistry
from .topics import (
    classify_subtopics, classify_topics, infer_product, normalize_product, sort_topics, topic_subtopics,
)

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


# A lettered circular (OC 94A) joins the family of its number only if its subject says
# it amends something, names the number, or shares a distinctive word with the family:
# OC 39A of 2025-26 (deemed approval) is not an addendum of OC 39 of 2017-18 (merchant
# onboarding).
_AMENDS_RE = re.compile(r"addend|amend|corrigend|revis|modif|extension|further to|in continuation|reminder",
                        re.IGNORECASE)
_SUBJECT_WORD_RE = re.compile(r"[a-z]{5,}")
_COMMON_SUBJECT_WORDS = {
    "circular", "circulars", "addendum", "implementation", "introduction", "guidelines", "guideline",
    "enhancement", "enhancements", "revision", "revised", "modification", "compliance", "members",
    "member", "banks", "payment", "payments", "transaction", "transactions", "process", "unified",
    "interface", "rupay", "effective", "regarding", "update", "updates", "change", "changes",
    "requirements", "participants", "ecosystem", "merchant", "merchants", "limit", "limits",
}


def own_circular_key(entry: CatalogEntry) -> str:
    """Key of a circular's own number ("94A"), or "" (also for an attachment).

    From the circular number when it is written with "OC" or "Circular"; else from the
    file name ("RuPay_I_OC023A_...pdf" for "NPCURuPay/023A/2023-24"), but only when the
    circular number holds that number: the file name "Compliance to Circular 15B and
    32" names the circulars NPCI/2018-19/IS/001 is about, not its own number.
    """
    if entry.attached_to:
        return ""
    key = first_circular_key(entry.circular_number)
    if key:
        return key
    key = first_circular_key(Path(entry.filename).stem.replace("_", " "))
    if not key:
        return ""
    number, letter = split_key(key)
    if has_own_number(entry.circular_number) and not re.search(
        rf"(?<!\d)0*{number}\s*{letter}(?![0-9A-Za-z])", entry.circular_number, re.IGNORECASE
    ):
        return ""
    return key


def _subject_words(entry: CatalogEntry) -> set:
    return set(_SUBJECT_WORD_RE.findall((entry.subject or "").lower())) - _COMMON_SUBJECT_WORDS


def link_addenda(entries: List[CatalogEntry]) -> Dict[str, List[str]]:
    """linked doc_ids by doc_id, newest financial year first. Two circulars are linked when

    - they share a number and at least one has a letter suffix (OC 94 and OC 94A; OC
      141B and OC 141D, addenda of one circular even when OC 141 itself is not
      indexed), and the lettered one is related to the family (see _AMENDS_RE). Two
      circulars with the same number and no suffix are not linked: OC 97 is both an
      IMPS-and-UPI circular and a UPI one.
    - one names the other's number in its subject ("Extension to UPI circular OC No.
      60") and exactly one circular has that number.

    UPI numbers run on across years; RuPay numbers restart each financial year, so
    RuPay circulars are matched within their year.
    """
    own = [(own_circular_key(e), e) for e in entries if not e.attached_to]
    keyed = [(key, e) for key, e in own if key]

    def scope(entry: CatalogEntry) -> tuple:
        return (entry.product, entry.financial_year if entry.product == "rupay" else "")

    families: Dict[tuple, List[tuple]] = defaultdict(list)
    by_key: Dict[tuple, List[CatalogEntry]] = defaultdict(list)
    for key, entry in keyed:
        families[scope(entry) + (split_key(key)[0],)].append((key, entry))
        by_key[(entry.product, key)].append(entry)

    linked: Dict[str, set] = defaultdict(set)

    def link(a: CatalogEntry, b: CatalogEntry) -> None:
        if a.doc_id != b.doc_id:
            linked[a.doc_id].add(b.doc_id)
            linked[b.doc_id].add(a.doc_id)

    for members in families.values():
        for key, entry in members:
            number, letter = split_key(key)
            if not letter:
                continue
            others = [(k, e) for k, e in members if k != key]
            words = _subject_words(entry)
            related = (
                _AMENDS_RE.search(entry.subject or "")
                or number in {split_key(k)[0] for k in circular_keys(entry.subject)}
                or any(words & _subject_words(e) for _, e in others)
            )
            if related:
                for _, other in others:
                    link(entry, other)

    for key, entry in own:
        for ref in circular_keys(entry.subject) - {key}:
            found = [e for e in by_key.get((entry.product, ref), []) if e.doc_id != entry.doc_id]
            if entry.product == "rupay":
                found = [e for e in found if e.financial_year == entry.financial_year]
            if len(found) == 1:
                link(entry, found[0])

    by_id = {e.doc_id: e for e in entries}
    return {
        doc_id: sorted(ids, key=lambda d: (fy.sort_key(by_id[d].financial_year), by_id[d].filename.lower()),
                       reverse=True)
        for doc_id, ids in linked.items()
    }


# Yearly reissues (see link_series). Words that do not tell one document from another,
# and card variants: "Platinum and Select" (2025-26) is what "Premium" was before.
_SERIES_MIN_SIMILARITY = 0.6
_SERIES_STOP_WORDS = {
    "for", "the", "and", "of", "regarding", "revised", "rupay", "npci", "pdf", "cards", "card",
    "with", "from", "under", "this", "document", "annexure", "fy",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
}
# An addendum changes a circular; it does not reissue it (see link_addenda).
_ADDENDUM_RE = re.compile(r"addend|corrigend|amendment", re.IGNORECASE)
_SERIES_VARIANTS = {"platinum": "premium", "select": "premium", "premium": "premium", "higher": "premium",
                    "variant": "premium", "pmjdy": "pmjdy", "nonpremium": "nonpremium"}
_DOWNLOAD_SUFFIX = re.compile(r"(?:_[0-9a-f]{8})?$")


def series_title_words(entry: CatalogEntry) -> set:
    """Words of an entry's subject and file name with years, numbers and download ids
    removed, card variants named one way, and "annexure b" as one word."""
    name = _DOWNLOAD_SUFFIX.sub("", Path(entry.filename).stem)
    text = f"{entry.subject} {name}".lower().replace("annerxure", "annexure").replace("_", " ")
    text = re.sub(r"non[\s-]*premium", "nonpremium", text)
    text = re.sub(r"(?:19|20)?\d{2}\s*[-–/]\s*\d{2,4}", " ", text)
    words = {f"annex{letter}" for letter in re.findall(r"annexure\s*[-–:]?\s*([a-z])\b", text)}
    for word in re.findall(r"[a-z]{3,}", text):
        if word not in _SERIES_STOP_WORDS:
            words.add(_SERIES_VARIANTS.get(word, word))
    return words


def link_series(entries: List[CatalogEntry]) -> Dict[str, List[str]]:
    """Other years of the same document, newest first, by doc_id.

    NPCI reissues some documents every financial year with nearly the same text: the
    RuPay insurance program circulars and their Annexures A to D (claims process, FAQs,
    claim form, declaration form), one set for each card variant, and the yearly
    self-attestation circulars. Two entries are one series when

    - both name a financial year in their subject or file name ("Claim Form 2023-24",
      "Self-Attestation ... for F.Y. 2025-26"), which a yearly document does; circulars
      with similar subjects and no year in them are usually different rules;
    - they are of one product and different financial years, and neither is an addendum;
    - their title words (see series_title_words) mostly agree (Jaccard similarity at
      least 0.6), and they name the same annexure letter and card variant.
    """
    def names_year(entry: CatalogEntry) -> bool:
        return bool(fy.from_range_text(f"{entry.subject} {Path(entry.filename).stem.replace('_', '-')}"))

    dated = [
        e for e in entries
        if e.financial_year and e.financial_year != fy.UNDATED and names_year(e)
        and not _ADDENDUM_RE.search(f"{e.subject} {e.filename}")
    ]
    words = {e.doc_id: series_title_words(e) for e in dated}

    def marks(doc_id: str) -> set:
        return {w for w in words[doc_id]
                if w.startswith("annex") or w == "closure" or w in _SERIES_VARIANTS.values()}

    parent = {e.doc_id: e.doc_id for e in dated}

    def root(doc_id: str) -> str:
        while parent[doc_id] != doc_id:
            parent[doc_id] = parent[parent[doc_id]]
            doc_id = parent[doc_id]
        return doc_id

    for i, a in enumerate(dated):
        for b in dated[i + 1:]:
            if a.product != b.product or a.financial_year == b.financial_year:
                continue
            wa, wb = words[a.doc_id], words[b.doc_id]
            if not wa or not wb or marks(a.doc_id) != marks(b.doc_id):
                continue
            if len(wa & wb) / len(wa | wb) >= _SERIES_MIN_SIMILARITY:
                parent[root(a.doc_id)] = root(b.doc_id)

    groups: Dict[str, List[CatalogEntry]] = defaultdict(list)
    for entry in dated:
        groups[root(entry.doc_id)].append(entry)
    series: Dict[str, List[str]] = {}
    for members in groups.values():
        if len({m.financial_year for m in members}) < 2:
            continue
        ordered = sorted(members, key=lambda e: (fy.sort_key(e.financial_year), e.filename.lower()), reverse=True)
        for entry in ordered:
            series[entry.doc_id] = [m.doc_id for m in ordered if m.doc_id != entry.doc_id]
    return series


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
        from .pdf_extractor import make_doc_id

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
