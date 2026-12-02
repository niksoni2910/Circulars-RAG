"""Corpus-level PageIndex tree and per-document tree storage."""

import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from .models import DocumentTree, CatalogEntry

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "where",
    "which", "who", "why", "with", "about", "does", "do", "can", "could", "should",
}


class PageIndexCatalog:
    """Manage document trees and a year-grouped corpus routing tree."""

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
        tree_filename = f"{tree.metadata.doc_id}_tree.json"
        tree_path = self.trees_dir / tree_filename
        tree_path.write_text(tree.model_dump_json(indent=2), encoding="utf-8")

        entry = CatalogEntry(
            doc_id=tree.metadata.doc_id,
            filename=tree.metadata.filename,
            circular_number=tree.metadata.circular_number,
            date=tree.metadata.date,
            subject=tree.metadata.subject,
            references=tree.metadata.references,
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
        return (self.trees_dir / f"{doc_id}_tree.json").exists()

    def load_catalog(self) -> List[CatalogEntry]:
        """Flatten document leaves from the corpus tree.

        Older installations are migrated from catalog.json on first read.
        """
        if not self.corpus_tree_path.exists():
            if not self.legacy_catalog_path.exists():
                return []
            try:
                raw = json.loads(self.legacy_catalog_path.read_text(encoding="utf-8"))
                entries = [CatalogEntry.model_validate(item) for item in raw]
                self.save_catalog(entries)
                return entries
            except Exception as exc:
                logger.warning("Failed to migrate legacy catalog.json (%s).", exc)
                return []

        try:
            root = json.loads(self.corpus_tree_path.read_text(encoding="utf-8"))
            entries = []
            for group in root.get("children", []):
                for leaf in group.get("children", []):
                    if leaf.get("node_type") == "document" and isinstance(leaf.get("metadata"), dict):
                        entries.append(CatalogEntry.model_validate(leaf["metadata"]))
            # A prior interrupted migration may have left the old file behind.
            if self.legacy_catalog_path.exists():
                self.legacy_catalog_path.unlink()
            return entries
        except Exception as exc:
            logger.warning("Failed to read corpus tree (%s).", exc)
            return []

    def save_catalog(self, entries: List[CatalogEntry]) -> None:
        """Persist document metadata as a year-grouped corpus tree."""
        sorted_entries = sorted(entries, key=lambda e: (self._year_for_entry(e), e.filename.lower()), reverse=True)
        grouped: Dict[str, List[CatalogEntry]] = defaultdict(list)
        for entry in sorted_entries:
            grouped[self._year_for_entry(entry)].append(entry)

        children = []
        for year in sorted(grouped, reverse=True):
            docs = grouped[year]
            # Parent summaries help a tree reader understand and route into a
            # branch; leaf summaries carry the compact description used to
            # choose the individual circular.
            group_summary = " ".join(
                self._entry_summary(e) for e in docs if self._entry_summary(e)
            )
            children.append({
                "node_id": f"year-{year.lower().replace(' ', '-')}",
                "node_type": "year_group",
                "title": f"Circulars issued in {year}",
                "summary": f"{len(docs)} circulars. " + group_summary[:3000],
                "children": [
                    {
                        "node_id": entry.doc_id,
                        "node_type": "document",
                        "title": entry.subject or entry.filename,
                        "summary": self._entry_summary(entry),
                        "metadata": entry.model_dump(),
                    }
                    for entry in sorted(docs, key=lambda e: e.filename.lower())
                ],
            })

        payload = {
            "schema_version": 1,
            "node_id": "root",
            "node_type": "corpus_root",
            "title": "NPCI UPI Circulars",
            "summary": f"{len(sorted_entries)} circulars organized into {len(children)} year groups.",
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
        for entry in entries:
            fields[entry.doc_id] = {
                "number": f"{entry.circular_number} {entry.filename}",
                "subject": entry.subject,
                "references": " ".join(entry.references),
                "summary": self._entry_summary(entry),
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

    def format_for_llm(self, entries: Optional[List[CatalogEntry]] = None) -> str:
        items = entries if entries is not None else self.load_catalog()
        lines = []
        for e in items:
            refs = f" | Refs: {', '.join(e.references)}" if e.references else ""
            desc = self._entry_summary(e)
            lines.append(
                f"- doc_id: {e.doc_id}\n"
                f"  circular: {e.circular_number or 'N/A'} | date: {e.date or 'N/A'} | pages: {e.page_count}{refs}\n"
                f"  subject: {e.subject}\n"
                f"  summary: {desc}"
            )
        return "\n".join(lines)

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
