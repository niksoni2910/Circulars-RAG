import pytest

from pageindex_rag.config import PipelineConfig
from pageindex_rag.models import CircularMetadata, DocumentTree, PageContent, PageNode
from pageindex_rag.ingestion.tree_indexer import PageIndexTreeBuilder


class _SummaryLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(kwargs)
        self.messages = messages
        return next(self.responses)


def _tree():
    return DocumentTree(
        metadata=CircularMetadata(
            doc_id="test-circular",
            filename="test.pdf",
            circular_number="OC 24",
            date="July 5, 2017",
            subject="Corporate disbursements",
            doc_description="Old description.",
            page_count=2,
        ),
        structure=[
            PageNode(
                node_id="0001",
                title="Rules",
                start_index=1,
                end_index=2,
                summary="Old section summary.",
                nodes=[
                    PageNode(
                        node_id="0001.1",
                        title="Member bank checks",
                        start_index=2,
                        end_index=2,
                        summary="Old child summary.",
                    )
                ],
            )
        ],
        pages=[
            PageContent(page_number=1, text="Rule text."),
            PageContent(page_number=2, text="MCC must not be 0000."),
        ],
    )


def _shape(nodes):
    return [
        (node.node_id, node.title, node.start_index, node.end_index, _shape(node.nodes))
        for node in nodes
    ]


def test_resummarize_tree_rewrites_summaries_without_changing_structure():
    tree = _tree()
    shape_before = _shape(tree.structure)
    pages_before = [page.model_dump() for page in tree.pages]
    builder = PageIndexTreeBuilder(
        PipelineConfig(),
        _SummaryLLM([
            "The circular removes the 20-transaction restriction for pre-approved corporate debits. "
            "Member banks must apply the specified checks, including that MCC is not 0000.",
            "Member banks must ensure the debit side is an entity and the credit side is a person.",
            "This circular removes a transaction-count restriction for corporate UPI disbursements. "
            "Member banks must verify entity and person roles, pre-approval, and an MCC other than 0000.",
        ]),
    )

    builder.resummarize_tree(tree)

    assert _shape(tree.structure) == shape_before
    assert [page.model_dump() for page in tree.pages] == pages_before
    assert tree.structure[0].summary.startswith("The circular removes")
    assert "MCC is not 0000" in tree.structure[0].summary
    assert "0000" in tree.metadata.doc_description


def test_resummarize_tree_rejects_a_truncated_section_summary():
    tree = _tree()
    builder = PageIndexTreeBuilder(
        PipelineConfig(),
        _SummaryLLM([
            "The rule requires member banks to",
            "The rule requires member banks to",
            "The rule requires member banks to",
            "The rule requires member banks to",
        ]),
    )

    with pytest.raises(ValueError, match="incomplete summary"):
        builder.resummarize_tree(tree)

    assert tree.structure[0].summary == "Old section summary."


def test_incomplete_summary_is_retried_with_a_larger_response_budget():
    llm = _SummaryLLM(["The rule requires member banks to", "Member banks must apply the required checks."])
    builder = PageIndexTreeBuilder(PipelineConfig(), llm)
    node = PageNode(node_id="0001", title="Rules", start_index=1, end_index=1)

    summary = builder._generate_node_summary_llm(node, [PageContent(page_number=1, text="Rule text.")])

    assert summary == "Member banks must apply the required checks."
    assert len(llm.calls) == 2
    assert llm.calls[1]["max_tokens"] > llm.calls[0]["max_tokens"]


def test_oversized_summary_is_rebuilt_from_complete_text_chunks():
    llm = _SummaryLLM([
        "Incomplete response",
        "Still incomplete",
        "The first part sets the applicable transaction threshold.",
        "The second part states the exception and effective date.",
    ])
    config = PipelineConfig()
    config.llm.context_tokens = 65536
    builder = PageIndexTreeBuilder(config, llm)
    node = PageNode(node_id="0001", title="Rules", start_index=1, end_index=1)
    source = "Rule details. " * 800

    summary = builder._generate_node_summary_llm(
        node,
        [PageContent(page_number=1, text=source)],
    )

    assert "transaction threshold" in summary
    assert "exception and effective date" in summary
    assert summary.endswith(".")
    assert len(llm.calls) == 4


def test_large_section_summaries_are_compacted_for_the_document_description():
    tree = _tree()
    tree.structure[0].summary = "Distinctive rule and exact value. " * 1000
    builder = PageIndexTreeBuilder(PipelineConfig(), _SummaryLLM(["Search description is complete."]))

    description = builder._generate_doc_description_llm(
        tree.metadata, tree.structure, tree.pages, strict=True
    )

    assert description == "Search description is complete."


def test_indexing_keeps_the_short_summary_when_a_detailed_one_fails():
    tree = _tree()
    builder = PageIndexTreeBuilder(
        PipelineConfig(),
        _SummaryLLM([
            "cut", "cut", "cut", "cut",
            "Member banks must check that the MCC is not 0000.",
            "This circular sets checks for corporate disbursements.",
        ]),
    )

    builder.resummarize_tree(tree, strict=False)

    assert tree.structure[0].summary == "Old section summary."
    assert tree.structure[0].nodes[0].summary == "Member banks must check that the MCC is not 0000."
    assert tree.metadata.doc_description == "This circular sets checks for corporate disbursements."

