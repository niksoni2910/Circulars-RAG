"""Explicit, evidence-backed circular amendment and supersession relationships."""

import json
import re
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..common.circular_ids import circular_keys, first_circular_key


RELATION_TYPES = {
    "amends",
    "amended_by",
    "supersedes",
    "superseded_by",
    "withdraws",
    "withdrawn_by",
    "current_version_of",
}
VERIFICATION_STATES = {"verified", "unverified", "provisional"}
CIRCULAR_STATUSES = {
    "active", "consolidated", "partially_superseded", "superseded", "withdrawn", "unknown"
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class RuleRegistry:
    """Store directional relationships and statuses in an atomic JSON file.

    IDs are catalog ``doc_id`` values. No relation or status is inferred from dates.
    A verified relationship must identify its evidence source and evidence page.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if not self.path.exists():
            self._write({"schema_version": 1, "relationships": [], "statuses": {}})

    def _read(self) -> Dict[str, object]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            backup = self.path.with_suffix(".json.bak")
            if not backup.exists():
                raise
            data = json.loads(backup.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid rule registry: {self.path}")
        data.setdefault("schema_version", 1)
        data.setdefault("relationships", [])
        data.setdefault("statuses", {})
        return data

    def _write(self, data: Dict[str, object]) -> None:
        partial = self.path.with_suffix(".json.part")
        payload = json.dumps(data, indent=2, ensure_ascii=False)
        if self.path.exists():
            backup = self.path.with_suffix(".json.bak")
            backup.write_text(self.path.read_text(encoding="utf-8"), encoding="utf-8")
        partial.write_text(payload, encoding="utf-8")
        try:
            partial.replace(self.path)
        except PermissionError:
            # Windows may deny replacing a file while an editor or scanner has it open.
            # The previous content has already been backed up above.
            self.path.write_text(payload, encoding="utf-8")
            partial.unlink(missing_ok=True)

    def set_status(
        self,
        circular_id: str,
        status: str,
        *,
        effective_date: str = "",
        verification_status: str = "verified",
        evidence_source: str = "",
        evidence_filename: str = "",
        evidence_page: Optional[int] = None,
        evidence_summary: str = "",
    ) -> None:
        self.sync_statuses([{
            "circular_id": circular_id,
            "status": status,
            "effective_date": effective_date,
            "verification_status": verification_status,
            "evidence_source": evidence_source,
            "evidence_filename": evidence_filename,
            "evidence_page": evidence_page,
            "evidence_summary": evidence_summary,
        }])

    def sync_statuses(self, records: Iterable[Dict[str, object]]) -> int:
        """Upsert many statuses with one registry write; return changed record count."""
        normalized = []
        for item in records:
            circular_id = str(item["circular_id"])
            status = str(item["status"])
            effective_date = str(item.get("effective_date") or "")
            verification_status = str(item.get("verification_status") or "verified")
            evidence_source = str(item.get("evidence_source") or "")
            evidence_page = item.get("evidence_page")
            if status not in CIRCULAR_STATUSES:
                raise ValueError(f"Unsupported circular status: {status}")
            self._validate_evidence(verification_status, evidence_source, evidence_page)
            normalized.append({
                "circular_id": circular_id,
                "status": status,
                "effective_date": effective_date or None,
                "verification_status": verification_status,
                "evidence_source": evidence_source or None,
                "evidence_filename": item.get("evidence_filename") or None,
                "evidence_page": evidence_page,
                "evidence_summary": item.get("evidence_summary") or None,
            })

        with self._lock:
            data = self._read()
            changed = 0
            for record in normalized:
                circular_id = record["circular_id"]
                previous = data["statuses"].get(circular_id)
                if previous and all(previous.get(key) == value for key, value in record.items()):
                    continue
                data["statuses"][circular_id] = {**record, "updated_at": _timestamp()}
                changed += 1
            if changed:
                self._write(data)
            return changed

    def upsert_relationship(
        self,
        source_id: str,
        relation_type: str,
        related_id: str,
        *,
        effective_date: str = "",
        scope: str = "",
        verification_status: str = "verified",
        evidence_source: str = "",
        evidence_filename: str = "",
        evidence_page: Optional[int] = None,
        evidence_summary: str = "",
    ) -> None:
        if relation_type not in RELATION_TYPES:
            raise ValueError(f"Unsupported relationship type: {relation_type}")
        if source_id == related_id:
            raise ValueError("A circular cannot be related to itself")
        self._validate_evidence(verification_status, evidence_source, evidence_page)
        record = {
            "source_id": source_id,
            "relation_type": relation_type,
            "related_id": related_id,
            "effective_date": effective_date or None,
            "scope": scope or None,
            "verification_status": verification_status,
            "evidence_source": evidence_source or None,
            "evidence_filename": evidence_filename or None,
            "evidence_page": evidence_page,
            "evidence_summary": evidence_summary or None,
            "updated_at": _timestamp(),
        }
        key = (source_id, relation_type, related_id)
        with self._lock:
            data = self._read()
            records = [
                item for item in data["relationships"]
                if (item.get("source_id"), item.get("relation_type"), item.get("related_id")) != key
            ]
            records.append(record)
            records.sort(key=lambda item: (
                item.get("source_id", ""), item.get("relation_type", ""), item.get("related_id", "")
            ))
            data["relationships"] = records
            self._write(data)

    def sync_provisional_relationships(self, records: Iterable[Dict[str, object]]) -> int:
        """Upsert provisional relationship candidates without overwriting verified edges."""
        normalized: List[Dict[str, object]] = []
        for item in records:
            source_id = str(item["source_id"])
            relation_type = str(item["relation_type"])
            related_id = str(item["related_id"])
            if relation_type not in RELATION_TYPES:
                raise ValueError(f"Unsupported relationship type: {relation_type}")
            if source_id == related_id:
                continue
            verification_status = str(item.get("verification_status") or "provisional")
            if verification_status == "verified":
                raise ValueError("sync_provisional_relationships cannot mark records verified")
            evidence_source = str(item.get("evidence_source") or "")
            evidence_page = item.get("evidence_page")
            self._validate_evidence(verification_status, evidence_source, evidence_page)
            normalized.append({
                "source_id": source_id,
                "relation_type": relation_type,
                "related_id": related_id,
                "effective_date": (str(item.get("effective_date") or "") or None),
                "scope": (str(item.get("scope") or "") or None),
                "verification_status": verification_status,
                "evidence_source": evidence_source or None,
                "evidence_filename": (str(item.get("evidence_filename") or "") or None),
                "evidence_page": evidence_page,
                "evidence_summary": (str(item.get("evidence_summary") or "") or None),
            })

        compare_keys = (
            "source_id", "relation_type", "related_id", "effective_date", "scope",
            "verification_status", "evidence_source", "evidence_filename", "evidence_page", "evidence_summary",
        )
        with self._lock:
            data = self._read()
            by_key: Dict[Tuple[str, str, str], Dict[str, object]] = {
                (
                    str(r.get("source_id", "")),
                    str(r.get("relation_type", "")),
                    str(r.get("related_id", "")),
                ): r
                for r in data["relationships"]
            }
            changed = 0
            for record in normalized:
                key = (str(record["source_id"]), str(record["relation_type"]), str(record["related_id"]))
                existing = by_key.get(key)
                if existing and existing.get("verification_status") == "verified":
                    continue
                if existing and all(existing.get(k) == record.get(k) for k in compare_keys):
                    continue
                by_key[key] = {**record, "updated_at": _timestamp()}
                changed += 1
            if changed:
                records_list = list(by_key.values())
                records_list.sort(key=lambda item: (
                    str(item.get("source_id", "")),
                    str(item.get("relation_type", "")),
                    str(item.get("related_id", "")),
                ))
                data["relationships"] = records_list
                self._write(data)
            return changed

    @staticmethod
    def _validate_evidence(verification_status: str, evidence_source: str, evidence_page: Optional[int]) -> None:
        if verification_status not in VERIFICATION_STATES:
            raise ValueError(f"Unsupported verification status: {verification_status}")
        manifest_evidence = bool(evidence_source and evidence_source.startswith("manifest:"))
        if verification_status == "verified" and (
            not evidence_source or (evidence_page is None and not manifest_evidence)
        ):
            raise ValueError("Verified records require evidence_source and evidence_page, except manifest records")

    def get_status(self, circular_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            return self._read()["statuses"].get(circular_id)

    def relationships_for(self, circular_ids: Iterable[str]) -> List[Dict[str, object]]:
        wanted = set(circular_ids)
        if not wanted:
            return []
        with self._lock:
            records = self._read()["relationships"]
        return [
            dict(item) for item in records
            if item.get("source_id") in wanted or item.get("related_id") in wanted
        ]

    def verified_neighbors(self, circular_id: str) -> List[Tuple[str, Dict[str, object]]]:
        """Return only explicitly verified adjacent records, ordered toward newer rules."""
        results = []
        for relation in self.relationships_for([circular_id]):
            if relation.get("verification_status") != "verified":
                continue
            source = relation["source_id"]
            related = relation["related_id"]
            kind = relation["relation_type"]
            if circular_id == source:
                neighbor = related
                preferred = kind in {"amended_by", "superseded_by", "withdrawn_by"}
            else:
                neighbor = source
                preferred = kind in {"amends", "supersedes", "withdraws", "current_version_of"}
            results.append((neighbor, {**relation, "preferred_current": preferred}))
        results.sort(key=lambda item: (not item[1]["preferred_current"], item[0]))
        return results

    def expand_verified(self, circular_ids: List[str], limit: int = 4) -> Tuple[List[str], Dict[str, str]]:
        """Expand a selected set through verified links only, with bounded traversal."""
        selected = list(dict.fromkeys(circular_ids))
        origins: Dict[str, str] = {}
        cursor = 0
        while cursor < len(selected) and len(origins) < limit:
            current = selected[cursor]
            for neighbor, _ in self.verified_neighbors(current):
                if neighbor in selected:
                    continue
                selected.append(neighbor)
                origins[neighbor] = current
                if len(origins) >= limit:
                    break
            cursor += 1
        return selected, origins

    def context_for(self, circular_ids: Iterable[str]) -> Dict[str, object]:
        """Return graph edges and statuses relevant to selected circular IDs."""
        ids = set(circular_ids)
        relationships = self.relationships_for(ids)
        involved = ids | {
            item[key] for item in relationships for key in ("source_id", "related_id")
        }
        with self._lock:
            all_statuses = self._read()["statuses"]
        statuses = {doc_id: dict(all_statuses[doc_id]) for doc_id in involved if doc_id in all_statuses}
        return {
            "relationships": relationships,
            "statuses": statuses,
            "unverified_selected": sorted(
                doc_id for doc_id in ids
                if doc_id not in statuses and not any(
                    edge.get("verification_status") == "verified"
                    for edge in relationships
                    if edge.get("source_id") == doc_id or edge.get("related_id") == doc_id
                )
            ),
        }


_RELATION_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    (
        "supersedes",
        re.compile(
            r"\b(?:in\s+supersession\s+of|supersedes|replaces\s+(?:the\s+)?(?:earlier\s+)?circular)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "withdraws",
        re.compile(r"\b(?:withdraws|hereby\s+withdrawn|stands?\s+withdrawn)\b", re.IGNORECASE),
    ),
    (
        "amends",
        re.compile(
            r"\b(?:addendum\s+to|corrigendum\s+to|amendment\s+to|amends|"
            r"partial\s+modification\s+(?:of|to)|in\s+continuation\s+(?:of|to)|extension\s+to|modifies)\b",
            re.IGNORECASE,
        ),
    ),
)


def extract_relationship_candidates(
    trees: Iterable[Any], entries_by_id: Dict[str, Any]
) -> List[Dict[str, object]]:
    """Scan circular preambles (first 2 pages and subject) for explicit relationship cues.

    Candidates are emitted with ``verification_status="provisional"`` and exact page
    evidence so a human reviewer can verify them before retrieval expands along them.
    """
    by_key: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    own_keys: Dict[str, str] = {}
    for entry in entries_by_id.values():
        if getattr(entry, "attached_to", ""):
            continue
        key = first_circular_key(getattr(entry, "circular_number", "")) or first_circular_key(
            Path(getattr(entry, "filename", "")).stem.replace("_", " ")
        )
        if key:
            own_keys[entry.doc_id] = key
            by_key[(getattr(entry, "product", "upi"), key)].append(entry)

    candidates: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    for tree in trees:
        meta = tree.metadata
        source_id = meta.doc_id
        entry = entries_by_id.get(source_id)
        if not entry or getattr(entry, "attached_to", ""):
            continue
        product = getattr(entry, "product", "upi")
        own_key = own_keys.get(source_id, "")
        evidence_source = meta.circular_number or meta.filename

        snippets: List[Tuple[int, str]] = []
        if meta.subject:
            snippets.append((1, meta.subject))
        for page in tree.pages[:2]:
            for raw_sentence in re.split(r"(?<=[.!?])\s+|\n+", page.text or ""):
                sentence = re.sub(r"\s+", " ", raw_sentence).strip()
                if sentence:
                    snippets.append((page.page_number, sentence))

        for page_no, sentence in snippets:
            refs = circular_keys(sentence) - ({own_key} if own_key else set())
            if not refs:
                continue
            matched_rel = ""
            for rel_type, pattern in _RELATION_PATTERNS:
                if pattern.search(sentence):
                    matched_rel = rel_type
                    break
            if not matched_rel:
                continue
            for ref in sorted(refs):
                targets = [e for e in by_key.get((product, ref), []) if e.doc_id != source_id]
                if product == "rupay" and getattr(entry, "financial_year", ""):
                    targets = [e for e in targets if e.financial_year == entry.financial_year]
                if len(targets) != 1:
                    continue
                target_id = targets[0].doc_id
                key = (source_id, matched_rel, target_id)
                if key not in candidates:
                    candidates[key] = {
                        "source_id": source_id,
                        "relation_type": matched_rel,
                        "related_id": target_id,
                        "effective_date": meta.date or "",
                        "verification_status": "provisional",
                        "evidence_source": evidence_source,
                        "evidence_filename": meta.filename,
                        "evidence_page": page_no,
                        "evidence_summary": sentence[:300],
                    }
    return list(candidates.values())
