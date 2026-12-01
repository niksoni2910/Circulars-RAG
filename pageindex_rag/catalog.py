"""Corpus-level Catalog manager for indexed PageIndex circular trees."""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

from .models import DocumentTree, CatalogEntry

logger = logging.getLogger(__name__)


class PageIndexCatalog:
    """Manages per-document PageIndex JSON trees and the master catalog.json."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.trees_dir = self.output_dir / "trees"
        self.catalog_path = self.output_dir / "catalog.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trees_dir.mkdir(parents=True, exist_ok=True)

    def save_document_tree(self, tree: DocumentTree) -> Path:
        """Save a DocumentTree JSON file and update catalog.json."""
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
        """Load a DocumentTree by doc_id."""
        tree_path = self.trees_dir / f"{doc_id}_tree.json"
        if not tree_path.exists():
            raise FileNotFoundError(f"PageIndex tree not found for doc_id='{doc_id}' at {tree_path}")
        return DocumentTree.model_validate_json(tree_path.read_text(encoding="utf-8"))

    def has_document(self, doc_id: str) -> bool:
        return (self.trees_dir / f"{doc_id}_tree.json").exists()

    def load_catalog(self) -> List[CatalogEntry]:
        """Load all CatalogEntry items from catalog.json."""
        if not self.catalog_path.exists():
            return []
        try:
            raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            return [CatalogEntry.model_validate(item) for item in raw]
        except Exception as exc:
            logger.warning("Failed to read catalog.json (%s), returning empty catalog.", exc)
            return []

    def save_catalog(self, entries: List[CatalogEntry]) -> None:
        """Persist catalog.json sorted by filename."""
        sorted_entries = sorted(entries, key=lambda e: e.filename.lower())
        payload = [e.model_dump() for e in sorted_entries]
        partial = self.catalog_path.with_suffix(".json.part")
        partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        partial.replace(self.catalog_path)  # never leaves a half-written catalog

    def remove_documents(self, doc_ids) -> None:
        """Drop entries from the catalog. Tree JSON files are kept."""
        drop = set(doc_ids)
        if drop:
            self.save_catalog([e for e in self.load_catalog() if e.doc_id not in drop])

    def format_for_llm(self, entries: Optional[List[CatalogEntry]] = None) -> str:
        """Format catalog entries into a compact list for Stage-1 LLM reasoning."""
        items = entries if entries is not None else self.load_catalog()
        lines = []
        for e in items:
            refs = f" | Refs: {', '.join(e.references)}" if e.references else ""
            desc = (e.doc_description or "").replace("\n", " ")[:220]
            lines.append(
                f"- doc_id: {e.doc_id}\n"
                f"  circular: {e.circular_number or 'N/A'} | date: {e.date or 'N/A'} | pages: {e.page_count}{refs}\n"
                f"  subject: {e.subject}\n"
                f"  summary: {desc}"
            )
        return "\n".join(lines)
