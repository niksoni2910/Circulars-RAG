from pathlib import Path
from typing import Any, Dict, List

from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.config import LLMConfig, PipelineConfig
from pageindex_rag.library import LibraryNavigator, read_choices
from pageindex_rag.models import CircularMetadata, DocumentTree, PageContent, PageNode
from pageindex_rag.retriever import VectorlessRetriever


class _TreeLLM:
    def __init__(self, node_id: str = "0002"):
        self.node_id = node_id
        self.calls = 0

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        self.calls += 1
        return {"thinking": "matched", "node_list": [{"node_id": self.node_id, "reason": "matched"}]}


def _retriever(tmp_path: Path, context_tokens: int, pages: int, llm: _TreeLLM):
    config = PipelineConfig(
        llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m",
                      context_tokens=context_tokens),
        output_dir=tmp_path / "pageindex",
    )
    catalog = PageIndexCatalog(config.output_dir)
    if pages <= 3:
        nodes = [
            PageNode(node_id=f"{page:04d}", title=f"Section {page}", start_index=page, end_index=page)
            for page in range(1, pages + 1)
        ]
    else:
        nodes = [
            PageNode(node_id="0001", title="Before", start_index=1, end_index=1),
            PageNode(node_id="0002", title="Target", start_index=10, end_index=11),
            PageNode(node_id="0003", title="After", start_index=60, end_index=60),
        ]
    tree = DocumentTree(
        metadata=CircularMetadata(
            doc_id="sample",
            filename="sample.pdf",
            circular_number="OC 1",
            page_count=pages,
        ),
        structure=nodes,
        pages=[PageContent(page_number=page, text=f"Page {page}") for page in range(1, pages + 1)],
    )
    catalog.save_document_tree(tree)
    retriever = VectorlessRetriever(config, llm, catalog)
    entries = {entry.doc_id: entry for entry in catalog.load_catalog()}
    return retriever, entries


def test_short_document_is_read_whole_without_tree_call_at_64k(tmp_path: Path):
    llm = _TreeLLM()
    retriever, entries = _retriever(tmp_path, 65536, 3, llm)

    selections, trace = retriever._search_selected("What is the rule?", [{"doc_id": "sample"}], entries)
    retrieved_nodes, doc_pages = retriever._collect_doc_pages(selections, entries)

    assert llm.calls == 0
    assert trace["sample"]["selected_node_ids"] == ["all-pages"]
    assert [node.node_id for node in retrieved_nodes] == ["0001", "0002", "0003"]
    assert [page["page_number"] for page in doc_pages[0]] == [1, 2, 3]


def test_whole_short_document_is_kept_intact_when_other_pages_compete(tmp_path: Path):
    retriever, _ = _retriever(tmp_path, 65536, 3, _TreeLLM())
    retriever.config.retrieval.max_total_pages_in_context = 4

    def pages_for(doc_id: str, count: int):
        return [
            {
                "doc_id": doc_id,
                "filename": f"{doc_id}.pdf",
                "circular_number": doc_id,
                "date": "",
                "page_number": page,
                "text": "short page",
            }
            for page in range(1, count + 1)
        ]

    packed = retriever._pack_pages_context(
        "question", [pages_for("sample", 3), pages_for("other", 5)], {"sample"}
    )

    assert [(page["doc_id"], page["page_number"]) for page in packed] == [
        ("sample", 1),
        ("sample", 2),
        ("sample", 3),
        ("other", 1),
    ]


def test_neighboring_pages_are_added_only_at_64k(tmp_path: Path):
    high_llm = _TreeLLM()
    high_context, high_entries = _retriever(tmp_path / "high", 65536, 60, high_llm)
    high_selections, _ = high_context._search_selected(
        "What is the rule?", [{"doc_id": "sample"}], high_entries
    )
    _, high_pages = high_context._collect_doc_pages(high_selections, high_entries)

    low_llm = _TreeLLM()
    low_context, low_entries = _retriever(tmp_path / "low", 8192, 60, low_llm)
    low_selections, _ = low_context._search_selected(
        "What is the rule?", [{"doc_id": "sample"}], low_entries
    )
    _, low_pages = low_context._collect_doc_pages(low_selections, low_entries)

    assert [page["page_number"] for page in high_pages[0]] == [9, 10, 11, 12]
    assert [page["page_number"] for page in low_pages[0]] == [10, 11]
    assert high_llm.calls == low_llm.calls == 1


def test_context_size_selects_larger_retrieval_defaults(tmp_path: Path, monkeypatch):
    for name in (
        "MAX_DOCS_TO_RETRIEVE",
        "MAX_NODES_PER_DOC",
        "MAX_TOTAL_PAGES_IN_CONTEXT",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "8192")
    small = PipelineConfig.from_env(env_path=tmp_path / "not-present.env")
    assert (small.retrieval.max_docs_to_retrieve, small.retrieval.max_nodes_per_doc,
            small.retrieval.max_total_pages_in_context) == (4, 5, 20)

    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "65536")
    large = PipelineConfig.from_env(env_path=tmp_path / "not-present.env")
    assert (large.retrieval.max_docs_to_retrieve, large.retrieval.max_nodes_per_doc,
            large.retrieval.max_total_pages_in_context) == (6, 8, 40)
    direct = PipelineConfig(llm=LLMConfig(context_tokens=65536))
    assert (direct.retrieval.max_docs_to_retrieve, direct.retrieval.max_nodes_per_doc,
            direct.retrieval.max_total_pages_in_context) == (6, 8, 40)


def test_context_size_selects_more_topics(tmp_path: Path):
    library_dir = tmp_path / "library"
    library_dir.mkdir()
    (library_dir / "agents.md").write_text("### 1. [UPI](upi/agents.md)\n", encoding="utf-8")
    product_guide = library_dir / "upi" / "agents.md"
    product_guide.parent.mkdir(parents=True)
    product_guide.write_text(
        "### 1. [Limits](limits/agents.md)\n"
        "### 2. [Disputes](disputes/agents.md)\n"
        "### 3. [Security](security/agents.md)\n",
        encoding="utf-8",
    )
    for folder in ("limits", "disputes", "security"):
        topic_guide = product_guide.parent / folder / "agents.md"
        topic_guide.parent.mkdir()
        topic_guide.write_text("", encoding="utf-8")

    def route_topics(context_tokens: int):
        config = PipelineConfig(
            llm=LLMConfig(api_key="k", base_url="http://localhost:1/v1", model_name="m",
                          context_tokens=context_tokens)
        )
        navigator = LibraryNavigator(config, object(), library_dir)

        def choose(guide, subject, task, max_choices):
            return [
                (title, folder) for _, title, folder in read_choices(guide)[:max_choices]
            ], "test"

        navigator.choose = choose
        return navigator.route("UPI question").topics

    assert len(route_topics(8192)) == 2
    assert len(route_topics(65536)) == 3
