"""Term index: like the index at the back of a book, from words to the sections that use them.

A topic guide shows each circular by its subject and description. A question often
asks about a detail that only a section names: OC 57's subject is "Changes in PSP &
Customer communication to prevent fraudulent transactions", and its section "Account
Number Masking Protocol" is what a question about showing account numbers needs.

The index is built from every circular's PageIndex tree: its subject and description,
and each section's title and summary (written when the tree was built). At a question,
the LLM names the terms to look up (LibraryNavigator.index_terms); a section matches a
term when it holds every word of it. The circulars found are listed to the LLM with the
matching section titles, and the LLM chooses from them as from a topic guide. Nothing
here ranks text by similarity: a term either names a section or it does not.

Saved as outputs/pageindex/term_index.json and rebuilt when a tree file changes.
"""

import hashlib
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from ..models import CatalogEntry, DocumentTree, PageNode

logger = logging.getLogger(__name__)

INDEX_NAME = "term_index.json"
INDEX_VERSION = 1
# A term found in more circulars than this is too general to point anywhere ("account",
# "settlement"); it is left out, as a book's index leaves out words on every page.
MAX_DOCS_PER_TERM = 12
# Circulars listed to the LLM from the index for one question.
MAX_INDEX_DOCS = 6

_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "has", "have", "its", "all",
    "any", "can", "may", "must", "shall", "will", "not", "but", "per", "via", "into", "onto", "about",
    "under", "over", "such", "each", "other", "also", "than", "then", "when", "which", "who", "what",
    "how", "why", "where", "their", "there", "these", "those", "been", "being", "upi", "rupay", "npci",
    "circular", "circulars", "bank", "banks", "member", "members", "transaction", "transactions",
}
_WORD_RE = re.compile(r"[a-z0-9]+")


def stem(word: str) -> str:
    """A light stem so "masking", "masked" and "mask", or "limbs" and "limb", meet."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def index_words(text: str) -> List[str]:
    """Stemmed words of a text that the index keeps: three letters or more, or with a
    digit ("91", "229a"), and not a stop word."""
    words = []
    for word in _WORD_RE.findall((text or "").lower()):
        if word in _STOP_WORDS or (len(word) < 3 and not any(c.isdigit() for c in word)):
            continue
        if word.isdigit() and len(word) < 2:
            continue
        words.append(stem(word))
    return words


@dataclass
class IndexHit:
    """A circular found in the index: the terms that found it and the sections they name."""

    doc_id: str
    terms: List[str] = field(default_factory=list)
    sections: List[str] = field(default_factory=list)


class TermIndex:
    """Sections (doc_id, node_id, title) and, for each stemmed word, the sections using it."""

    def __init__(self, sections: List[List[str]], postings: Dict[str, List[int]], fingerprint: str = ""):
        self.sections = sections
        self.postings = {word: set(ids) for word, ids in postings.items()}
        self.fingerprint = fingerprint

    # ------------------------------------------------------------ building

    @classmethod
    def build(cls, trees: Iterable[DocumentTree], fingerprint: str = "") -> "TermIndex":
        sections: List[List[str]] = []
        postings: Dict[str, Set[int]] = defaultdict(set)

        def add(doc_id: str, node_id: str, title: str, text: str) -> None:
            number = len(sections)
            sections.append([doc_id, node_id, title])
            for word in index_words(f"{title} {text}"):
                postings[word].add(number)

        def walk(doc_id: str, nodes: List[PageNode]) -> None:
            for node in nodes:
                add(doc_id, node.node_id, node.title, node.summary)
                walk(doc_id, node.nodes)

        for tree in trees:
            meta = tree.metadata
            add(meta.doc_id, "", meta.subject or meta.filename, meta.doc_description)
            walk(meta.doc_id, tree.structure)
        return cls(sections, {w: sorted(ids) for w, ids in postings.items()}, fingerprint)

    def to_json(self) -> str:
        return json.dumps({
            "version": INDEX_VERSION,
            "fingerprint": self.fingerprint,
            "sections": self.sections,
            "postings": {w: sorted(ids) for w, ids in sorted(self.postings.items())},
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> Optional["TermIndex"]:
        data = json.loads(text)
        if data.get("version") != INDEX_VERSION:
            return None
        return cls(data["sections"], data["postings"], data.get("fingerprint", ""))

    # ------------------------------------------------------------ looking up

    def sections_for(self, term: str) -> Set[int]:
        """Sections holding every word of a term (none for a term of only stop words)."""
        words = set(index_words(term))
        if not words:
            return set()
        found: Optional[Set[int]] = None
        for word in words:
            ids = self.postings.get(word, set())
            found = set(ids) if found is None else found & ids
            if not found:
                return set()
        return found or set()

    def lookup(self, terms: Iterable[str], allowed: Optional[Set[str]] = None,
               limit: int = MAX_INDEX_DOCS) -> List[IndexHit]:
        """Circulars whose sections hold a term, those found by more terms first.

        allowed: doc_ids to keep (for example the circulars of the products a question
        was routed to). A term found in more than MAX_DOCS_PER_TERM circulars is too
        general and is skipped; among terms that found the same number of circulars,
        a circular found by a rarer term comes first.
        """
        hits: Dict[str, IndexHit] = {}
        weight: Dict[str, float] = defaultdict(float)
        for term in terms:
            by_doc: Dict[str, List[str]] = defaultdict(list)
            for number in sorted(self.sections_for(term)):
                doc_id, _, title = self.sections[number]
                if allowed is None or doc_id in allowed:
                    by_doc[doc_id].append(title)
            if not by_doc or len(by_doc) > MAX_DOCS_PER_TERM:
                continue
            for doc_id, titles in by_doc.items():
                hit = hits.setdefault(doc_id, IndexHit(doc_id))
                hit.terms.append(term)
                hit.sections += [t for t in titles if t not in hit.sections]
                weight[doc_id] += 1 + 1 / len(by_doc)
        ranked = sorted(hits.values(), key=lambda h: (-len(h.terms), -weight[h.doc_id], h.doc_id))
        return ranked[:limit]


def tree_fingerprint(trees_dir: Path, doc_ids: Iterable[str]) -> str:
    """Changes when a circular is added or removed or its tree file is rewritten."""
    digest = hashlib.sha1()
    for doc_id in sorted(doc_ids):
        path = Path(trees_dir) / f"{doc_id}_tree.json"
        try:
            stat = path.stat()
            digest.update(f"{doc_id}:{stat.st_size}:{stat.st_mtime_ns};".encode())
        except OSError:
            digest.update(f"{doc_id}:missing;".encode())
    return digest.hexdigest()


def load_term_index(output_dir: Path, trees_dir: Path, entries: List[CatalogEntry]) -> TermIndex:
    """The saved term index, rebuilt from the trees first when one of them changed."""
    path = Path(output_dir) / INDEX_NAME
    fingerprint = tree_fingerprint(trees_dir, (e.doc_id for e in entries))
    if path.exists():
        try:
            index = TermIndex.from_json(path.read_text(encoding="utf-8"))
            if index and index.fingerprint == fingerprint:
                return index
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Rebuilding %s (%s)", INDEX_NAME, exc)

    def trees():
        for entry in entries:
            tree_path = Path(trees_dir) / f"{entry.doc_id}_tree.json"
            try:
                yield DocumentTree.model_validate_json(tree_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Term index: skipping %s (%s)", entry.doc_id, exc)

    index = TermIndex.build(trees(), fingerprint)
    try:
        partial = path.with_suffix(".json.part")
        partial.write_text(index.to_json(), encoding="utf-8")
        partial.replace(path)
    except OSError as exc:
        logger.warning("Could not save %s (%s)", INDEX_NAME, exc)
    return index
