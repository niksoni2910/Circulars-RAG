"""Tests for repairing LLM-built PageIndex structures (tree_indexer.clean_structure)."""

import re
from typing import Any, Dict, List

from pageindex_rag.config import PipelineConfig
from pageindex_rag.models import CircularMetadata, PageContent, PageNode
from pageindex_rag.ingestion.tree_indexer import PageIndexTreeBuilder, _allocate_page_budgets
from pageindex_rag.ingestion.tree_cleanup import clean_structure, clip_nodes


def _node(title: str, start: int, end: int, children=None) -> PageNode:
    return PageNode(node_id="tmp", title=title, start_index=start, end_index=end,
                    summary=f"{title} summary", nodes=children or [])


def _spans(nodes: List[PageNode]):
    return [(n.title, n.start_index, n.end_index) for n in nodes]


def _assert_partition(nodes: List[PageNode], page_count: int) -> None:
    """Top-level nodes cover 1..page_count in order, with no overlap or gap."""
    expected = 1
    for node in nodes:
        assert node.start_index == expected, _spans(nodes)
        assert node.end_index >= node.start_index
        expected = node.end_index + 1
    assert expected == page_count + 1, _spans(nodes)


def test_clip_nodes_drops_outside_and_clamps_inside():
    nodes = [_node("Old", 1, 2), _node("Runs over", 3, 6, [_node("Child", 5, 6)]), _node("Later", 7, 8)]
    clipped = clip_nodes(nodes, 3, 4)
    assert _spans(clipped) == [("Runs over", 3, 4)]
    assert clipped[0].nodes == []


def test_clean_structure_merges_sections_split_across_batches():
    nodes = [_node("Header", 1, 2), _node("Rules", 3, 4), _node("Rules (continued)", 5, 6), _node("Annexure", 7, 8)]
    cleaned = clean_structure(nodes, 8)
    assert _spans(cleaned) == [("Header", 1, 2), ("Rules", 3, 6), ("Annexure", 7, 8)]
    assert cleaned[1].summary == "Rules summary Rules (continued) summary"


def test_clean_structure_removes_repeats_and_overlaps():
    # Shapes seen in OC 242: a repeated header, a section restated with a longer
    # range, a node nested inside another, and a node starting inside the previous.
    nodes = [
        _node("Circular Header", 1, 1),
        _node("Annexure Reference", 2, 2),
        _node("Circular Header", 1, 1),
        _node("Scheme Objectives", 3, 5),
        _node("Annexures", 4, 4),
        _node("Scheme Objectives", 3, 6),
        _node("Scheme Components", 6, 8),
        _node("Scheme Components", 6, 8),
        _node("Governance", 10, 12),
    ]
    cleaned = clean_structure(nodes, 12)
    _assert_partition(cleaned, 12)
    assert _spans(cleaned) == [
        ("Circular Header", 1, 1),
        ("Annexure Reference", 2, 2),
        ("Scheme Objectives", 3, 6),
        ("Scheme Components", 7, 9),  # starts after Scheme Objectives; gap page 9 joins it
        ("Governance", 10, 12),
    ]
    assert _spans(cleaned[2].nodes) == [("Annexures", 4, 4)]


def test_clean_structure_merges_same_title_across_a_filled_gap():
    # Seen in OC 45: the header on page 1, its continuation on pages 3-4, page 2 unlabelled.
    nodes = [_node("Header and Subject", 1, 1), _node("Header and Subject", 3, 4),
             _node("Header and Subject", 5, 5), _node("Error Codes", 6, 6), _node("Error Codes", 7, 7)]
    cleaned = clean_structure(nodes, 7)
    assert _spans(cleaned) == [("Header and Subject", 1, 5), ("Error Codes", 6, 7)]


def test_clean_structure_keeps_both_descriptions_of_the_same_pages():
    # Seen in RuPay OC 049: page 1 described as both the header and the directives.
    nodes = [_node("Header and Subject", 1, 1), _node("Background and General Directives", 1, 1),
             _node("Annexure A", 2, 3)]
    cleaned = clean_structure(nodes, 3)
    assert _spans(cleaned) == [("Header and Subject; Background and General Directives", 1, 1), ("Annexure A", 2, 3)]
    assert "Background and General Directives summary" in cleaned[0].summary
    assert cleaned[0].nodes == []


def test_clean_structure_fills_leading_and_trailing_gaps():
    cleaned = clean_structure([_node("Middle", 3, 4)], 6)
    assert _spans(cleaned) == [("Middle", 1, 6)]


def test_clean_structure_drops_children_repeating_parent_title():
    parent = _node("Rules", 1, 4, [_node("Rules", 2, 2, [_node("Limits", 2, 2)]), _node("Timelines", 3, 4)])
    cleaned = clean_structure([parent], 4)
    assert _spans(cleaned[0].nodes) == [("Limits", 2, 2), ("Timelines", 3, 4)]


class _RepeatingLLM:
    """Mock model that repeats earlier sections and overruns each batch, as gemma did."""

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Any:
        sys_msg, user_msg = messages[0]["content"], messages[-1]["content"]
        if "continuing a PageIndex" in sys_msg:
            first, last = map(int, re.search(r"Next pages \((\d+)-(\d+)\)", user_msg).groups())
            return {"structure": [
                {"title": "Header", "start_index": 1, "end_index": 2, "summary": "repeat"},
                {"title": "Body", "start_index": first - 1, "end_index": last + 1, "summary": f"pages {first}-{last}"},
            ]}
        return {"structure": [
            {"title": "Header", "start_index": 1, "end_index": 1, "summary": "header"},
            {"title": "Body", "start_index": 2, "end_index": 2, "summary": "body start"},
        ]}

    def chat(self, messages, **kwargs) -> str:
        return "summary"


def test_large_section_gets_children_for_pages_its_children_miss():
    # Seen in OC 242 after the fix: an 18-page annexure with children on pages 3, 4 and 7 only.
    config = PipelineConfig()
    config.indexing.max_pages_per_node = 5
    builder = PageIndexTreeBuilder(config)
    pages = [PageContent(page_number=i, text=f"page {i}") for i in range(1, 20)]
    parent = _node("Annexure", 2, 19, [_node("Objectives", 3, 3), _node("Self-Declaration", 4, 4), _node("Components", 7, 7)])

    [split] = builder._split_large_nodes([parent], pages)

    covered = sorted(p for c in split.nodes for p in range(c.start_index, c.end_index + 1))
    assert covered == list(range(2, 20))
    assert all(c.end_index - c.start_index + 1 <= 5 for c in split.nodes)
    assert [c.start_index for c in split.nodes] == sorted(c.start_index for c in split.nodes)


def test_multi_pass_tree_has_no_repeats_or_overlaps():
    config = PipelineConfig()
    config.indexing.max_pages_per_node = 3
    builder = PageIndexTreeBuilder(config, _RepeatingLLM())
    pages = [PageContent(page_number=i, text=f"page {i} text") for i in range(1, 10)]
    metadata = CircularMetadata(doc_id="doc", filename="doc.pdf")

    nodes = builder._build_with_llm(pages, [], metadata)

    assert _spans(nodes) == [("Header", 1, 1), ("Body", 2, 9)]
    # Body spans 8 pages, more than max_pages_per_node, so it is split into page ranges.
    assert [(c.start_index, c.end_index) for c in nodes[1].nodes] == [(2, 4), (5, 7), (8, 9)]
    assert all(c.summary for c in nodes[1].nodes)


def test_dynamic_page_budget_does_not_truncate_dense_pages_at_8k():
    class _CaptureLLM:
        def __init__(self):
            self.prompts: List[str] = []

        def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Any:
            user_msg = messages[-1]["content"]
            self.prompts.append(user_msg)
            if "continuing a PageIndex" in messages[0]["content"]:
                first, last = map(int, re.search(r"Next pages \((\d+)-(\d+)\)", user_msg).groups())
                return {"structure": [{"title": "Dense", "start_index": first, "end_index": last, "summary": "ok"}]}
            return {"structure": [{"title": "Intro", "start_index": 1, "end_index": 2, "summary": "ok"}]}

    config = PipelineConfig()
    config.llm.context_tokens = 8192
    llm = _CaptureLLM()
    builder = PageIndexTreeBuilder(config, llm)
    tail_marker = "FINAL_ROW_MARKER_PAGE_3"
    dense_text = ("Dense regulatory content. " * 110) + tail_marker  # ~2,775 chars (> old 1,500 cap)
    pages = [
        PageContent(page_number=1, text="Short page 1"),
        PageContent(page_number=2, text="Short page 2"),
        PageContent(page_number=3, text=dense_text),
        PageContent(page_number=4, text="Short page 4"),
    ]
    metadata = CircularMetadata(doc_id="dense", filename="dense.pdf")
    builder._build_with_llm(pages, [], metadata)

    assert len(llm.prompts) == 2
    assert tail_marker in llm.prompts[1]

    # Short page 4 donates unused chars so page 3 keeps its full budget.
    budgets = _allocate_page_budgets(pages[2:], total_chars=4000)
    assert budgets[3] > 2000
