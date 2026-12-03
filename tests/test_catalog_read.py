"""Reading corpus_tree.json survives a brief failure (a file held by another process)."""

from pathlib import Path

from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.models import CircularMetadata, DocumentTree, PageContent, PageNode


def _tree(doc_id: str) -> DocumentTree:
    meta = CircularMetadata(doc_id=doc_id, filename=f"{doc_id}.pdf", product="rupay",
                            subject="RuPay AutoPay AFA limit", page_count=1)
    node = PageNode(node_id="0001", title="Compliance", start_index=1, end_index=1, summary="Notify.")
    return DocumentTree(metadata=meta, structure=[node], pages=[PageContent(page_number=1, text="page 1")])


def test_catalog_read_is_retried_after_a_brief_failure(tmp_path: Path, monkeypatch):
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    catalog.save_document_tree(_tree("autopay"))
    original = Path.read_text
    failures = {"left": 1}

    def flaky_read(self, *args, **kwargs):
        if self == catalog.corpus_tree_path and failures["left"]:
            failures["left"] -= 1
            raise PermissionError("file in use by another process")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read)
    assert [e.doc_id for e in catalog.load_catalog()] == ["autopay"]
    assert failures["left"] == 0
