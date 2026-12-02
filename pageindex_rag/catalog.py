"""Corpus-level PageIndex tree and per-document tree storage."""

import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from .models import DocumentTree, CatalogEntry
from .topics import classify_topics, infer_product, normalize_product, topic_search_terms

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_CIRCULAR_ID_RE = re.compile(
    r"\b(?:OC|Circular)\s*(?:No\.?\s*)?0*(\d{1,4})\s*([A-Z]?)\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "where",
    "which", "who", "why", "with", "about", "does", "do", "can", "could", "should",
}


class PageIndexCatalog:
    """Manage document trees and a year/topic-grouped corpus routing tree."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.trees_dir = self.output_dir / "trees"
        self.corpus_tree_path = self.output_dir / "corpus_tree.json"
        # Kept as a compatibility alias for callers that display the index path.
        self.catalog_path = self.corpus_tree_path
        self.legacy_catalog_path = self.output_dir / "catalog.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trees_dir.mkdir(parents=True, exist_ok=True)

    def save_document_tree(self, tree: DocumentTree) -> Path:
        """Save one PageIndex tree and update the corpus-level tree."""
        tree.metadata.product = normalize_product(
            tree.metadata.product or infer_product(tree.metadata.filename)
        )
        tree_filename = f"{tree.metadata.doc_id}_tree.json"
        tree_path = self.trees_dir / tree_filename
        tree_path.write_text(tree.model_dump_json(indent=2), encoding="utf-8")

        entry = CatalogEntry(
            doc_id=tree.metadata.doc_id,
            filename=tree.metadata.filename,
            product=normalize_product(tree.metadata.product),
            circular_number=tree.metadata.circular_number,
            date=tree.metadata.date,
            subject=tree.metadata.subject,
            references=tree.metadata.references,
            topics=classify_topics(
                tree.metadata.subject,
                tree.metadata.doc_description,
                tree.metadata.filename,
                product=tree.metadata.product,
            ),
            page_count=tree.metadata.page_count,
            doc_description=tree.metadata.doc_description,
            tree_file=str(Path("trees") / tree_filename),
            indexing_mode=tree.indexing_mode,
        )

        entries = {e.doc_id: e for e in self.load_catalog()}
        entries[entry.doc_id] = entry
        self.save_catalog(list(entries.values()))
        return tree_path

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
            root = json.loads(self.corpus_tree_path.read_text(encoding="utf-8"))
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
            if root.get("schema_version") != 3 and (entries or not root.get("children")):
                self.save_catalog(entries)
            # A prior interrupted migration may have left the old file behind.
            if self.legacy_catalog_path.exists():
                self.legacy_catalog_path.unlink()
            return entries
        except Exception as exc:
            logger.warning("Failed to read corpus tree (%s).", exc)
            return []

    def save_catalog(self, entries: List[CatalogEntry]) -> None:
        """Persist document metadata in year and topic groups."""
        entries = self._enrich_entries(entries)
        sorted_entries = sorted(entries, key=lambda e: (self._year_for_entry(e), e.filename.lower()), reverse=True)
        grouped: Dict[str, Dict[str, List[CatalogEntry]]] = defaultdict(lambda: defaultdict(list))
        for entry in sorted_entries:
            for topic in entry.topics:
                grouped[self._year_for_entry(entry)][topic].append(entry)

        children = []
        for year in sorted(grouped, reverse=True):
            topic_groups = []
            year_docs = {
                entry.doc_id: entry
                for docs in grouped[year].values()
                for entry in docs
            }
            year_summary = " ".join(self._entry_summary(e) for e in year_docs.values())
            for topic in sorted(grouped[year], key=lambda value: value.lower()):
                docs = grouped[year][topic]
                topic_summary = " ".join(self._entry_summary(e) for e in docs)
                topic_groups.append({
                    "node_id": f"topic-{year}-{self._slug(topic)}",
                    "node_type": "topic_group",
                    "title": topic,
                    "summary": f"{len(docs)} circulars. " + topic_summary[:3000],
                    "children": [
                        {
                            "node_id": f"{entry.doc_id}-{self._slug(topic)}",
                            "node_type": "document",
                            "title": entry.subject or entry.filename,
                            "summary": self._entry_summary(entry),
                            "metadata": entry.model_dump(),
                        }
                        for entry in sorted(docs, key=lambda e: e.filename.lower())
                    ],
                })
            children.append({
                "node_id": f"year-{year.lower().replace(' ', '-')}",
                "node_type": "year_group",
                "title": f"Circulars issued in {year}",
                "summary": f"{len(year_docs)} circulars across {len(topic_groups)} topics. "
                + year_summary[:3000],
                "children": topic_groups,
            })

        payload = {
            "schema_version": 3,
            "node_id": "root",
            "node_type": "corpus_root",
            "title": self._catalog_title(sorted_entries),
            "summary": f"{len(sorted_entries)} circulars organized by issue year and topic "
            f"across {len(children)} year groups.",
            "children": children,
        }
        partial = self.corpus_tree_path.with_suffix(".json.part")
        partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        partial.replace(self.corpus_tree_path)

        # Remove the old flat file only after the replacement is safely written.
        if self.legacy_catalog_path.exists():
            self.legacy_catalog_path.unlink()

    def shortlist(self, query: str, limit: int = 16) -> Tuple[List[CatalogEntry], float]:
        """Find likely document leaves with CPU-only lexical scoring.

        This is a coarse routing step; Gemma still selects among the shortlist,
        then PageIndex traverses the selected document trees.
        """
        entries = self.load_catalog()
        if len(entries) <= limit:
            return entries, 1.0 if entries else 0.0

        query_tokens = [t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOP_WORDS]
        if not query_tokens:
            return entries[:limit], 0.0

        fields: Dict[str, Dict[str, str]] = {}
        document_frequency = Counter()
        entries_by_id = {entry.doc_id: entry for entry in entries}
        for entry in entries:
            related_entries = [
                entries_by_id[doc_id]
                for doc_id in entry.related_doc_ids
                if doc_id in entries_by_id
            ]
            fields[entry.doc_id] = {
                "number": f"{entry.circular_number} {entry.filename}",
                "subject": entry.subject,
                "references": " ".join(entry.references),
                "summary": self._entry_summary(entry),
                "topics": " ".join(topic_search_terms(entry.topics)),
                "related": " ".join(
                    f"{related.circular_number} {related.subject}"
                    for related in related_entries
                ),
            }
            all_tokens = set(_TOKEN_RE.findall(" ".join(fields[entry.doc_id].values()).lower()))
            document_frequency.update(all_tokens)

        scored = []
        for entry in entries:
            field_tokens = {
                name: set(_TOKEN_RE.findall(value.lower()))
                for name, value in fields[entry.doc_id].items()
            }
            score = 0.0
            for token in set(query_tokens):
                idf = math.log(1 + (len(entries) - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5))
                weight = max(
                    (6.0 if token in field_tokens["number"] else 0.0),
                    (4.0 if token in field_tokens["subject"] else 0.0),
                    (5.0 if token in field_tokens["references"] else 0.0),
                    (3.0 if token in field_tokens["topics"] else 0.0),
                    (4.5 if token in field_tokens["related"] else 0.0),
                    (1.0 if token in field_tokens["summary"] else 0.0),
                )
                score += idf * weight

            # Explicit circular identifiers should route directly to their document.
            numeric_query = [t for t in query_tokens if t.isdigit()]
            number_tokens = field_tokens["number"]
            if numeric_query and any(t in number_tokens for t in numeric_query):
                score += 30.0
            scored.append((score, entry))

        scored.sort(key=lambda item: (item[0], item[1].filename.lower()), reverse=True)
        if not scored or scored[0][0] <= 0:
            return entries, 0.0

        selected = [entry for score, entry in scored[:limit] if score > 0]
        best = scored[0][0]
        confidence = min(1.0, best / 12.0)
        return selected or entries, confidence

    def remove_documents(self, doc_ids) -> None:
        """Remove document leaves from the corpus tree; keep per-document files."""
        drop = set(doc_ids)
        if drop:
            self.save_catalog([e for e in self.load_catalog() if e.doc_id not in drop])

    def format_for_llm(self, entries: Optional[List[CatalogEntry]] = None, numbered: bool = False) -> str:
        """List circulars for an LLM prompt.

        numbered=True labels them [1], [2], ... and leaves out the doc_id line,
        so the model answers with short numbers instead of copying long ids.
        """
        items = entries if entries is not None else self.load_catalog()
        blocks = self.format_blocks(items, with_doc_id=not numbered)
        if numbered:
            return "\n".join(f"[{n}] {block}" for n, block in enumerate(blocks, start=1))
        return "\n".join(f"- {block}" for block in blocks)

    def format_blocks(self, entries: List[CatalogEntry], with_doc_id: bool = True) -> List[str]:
        """One prompt block per entry, without the leading list marker."""
        entries_by_id = {entry.doc_id: entry for entry in self.load_catalog()}
        blocks = []
        for e in entries:
            refs = f" | Refs: {', '.join(e.references)}" if e.references else ""
            lines = [f"doc_id: {e.doc_id}"] if with_doc_id else []
            lines.append(f"product: {e.product.upper()}")
            lines.append(f"circular: {e.circular_number or 'N/A'} | date: {e.date or 'N/A'} | pages: {e.page_count}{refs}")
            if e.topics:
                lines.append(f"topics: {', '.join(e.topics)}")
            related_entries = [
                entries_by_id[doc_id] for doc_id in e.related_doc_ids if doc_id in entries_by_id
            ]
            if related_entries:
                labels = [
                    f"{entry.circular_number or entry.filename} - {_clip(entry.subject or entry.filename, 90)}"
                    for entry in related_entries[:3]
                ]
                more = f" (+{len(related_entries) - 3} more)" if len(related_entries) > 3 else ""
                lines.append(f"related circulars: {'; '.join(labels)}{more}")
            lines.append(f"subject: {e.subject}")
            lines.append(f"summary: {self._entry_summary(e)}")
            blocks.append("\n  ".join(lines))
        return blocks

    @classmethod
    def _enrich_entries(cls, entries: List[CatalogEntry]) -> List[CatalogEntry]:
        """Infer topics and resolve unambiguous circular references."""
        enriched = []
        for entry in entries:
            product = normalize_product(entry.product or infer_product(entry.filename))
            topics = classify_topics(
                entry.subject,
                entry.doc_description,
                entry.filename,
                product=product,
            )
            enriched.append(
                entry.model_copy(update={
                    "product": product,
                    "topics": topics,
                    "related_doc_ids": [],
                })
            )

        by_number: Dict[str, List[CatalogEntry]] = defaultdict(list)
        for entry in enriched:
            number = cls._circular_key(entry.circular_number) or cls._circular_key(entry.filename)
            if number:
                by_number[number].append(entry)

        related: Dict[str, set] = {entry.doc_id: set() for entry in enriched}
        for entry in enriched:
            for reference in entry.references:
                key = cls._circular_key(reference)
                matches = by_number.get(key, []) if key else []
                if len(matches) == 1 and matches[0].doc_id != entry.doc_id:
                    target = matches[0]
                    related[entry.doc_id].add(target.doc_id)
                    related[target.doc_id].add(entry.doc_id)

        return [
            entry.model_copy(update={"related_doc_ids": sorted(related[entry.doc_id])})
            for entry in enriched
        ]

    @staticmethod
    def _circular_key(value: str) -> str:
        match = _CIRCULAR_ID_RE.search(value or "")
        if not match:
            return ""
        return f"{int(match.group(1))}{match.group(2).upper()}"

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
    def _year_for_entry(entry: CatalogEntry) -> str:
        match = _YEAR_RE.search(entry.date or "")
        if match:
            return match.group(0)
        match = _YEAR_RE.search(entry.circular_number or "")
        return match.group(0) if match else "Undated"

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


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
