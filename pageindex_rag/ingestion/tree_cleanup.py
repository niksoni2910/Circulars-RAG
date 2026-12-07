"""Tidying a built tree: clipping, merging and cleaning its sections."""

import re
from typing import List

from ..models import PageNode


_CONTINUED_RE = re.compile(r"\((?:cont(?:inued|d)?\.?)\)|\b(?:cont(?:inued|d)\.?)$", re.IGNORECASE)


def _title_key(title: str) -> str:
    """Comparable form of a section title: no "(continued)", case or punctuation."""
    title = _CONTINUED_RE.sub("", title)
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def clip_nodes(nodes: List[PageNode], first_page: int, last_page: int) -> List[PageNode]:
    """Clamp nodes (and their children) to a page range, dropping nodes outside it."""
    clipped: List[PageNode] = []
    for node in nodes:
        if node.end_index < first_page or node.start_index > last_page:
            continue
        node.start_index = max(node.start_index, first_page)
        node.end_index = min(node.end_index, last_page)
        node.nodes = clip_nodes(node.nodes, node.start_index, node.end_index)
        clipped.append(node)
    return clipped


def _combine(target: PageNode, other: PageNode) -> None:
    """Fold another description of the same pages into target."""
    if _title_key(other.title) not in _title_key(target.title):
        target.title = f"{target.title}; {other.title}"
    target.summary = _merge_summaries(target.summary, other.summary)


def _merge_summaries(first: str, second: str, limit: int = 600) -> str:
    if not second or second in first:
        return first
    if not first or first in second:
        return second
    return (first + " " + second)[:limit]


def clean_structure(
    nodes: List[PageNode], last_page: int, first_page: int = 1, fill_gaps: bool = True
) -> List[PageNode]:
    """Repair a list of sibling nodes so that they are ordered and do not overlap.

    - Nodes are clamped to [first_page, last_page] and sorted by page.
    - A node with the same title as the one before it, touching or overlapping
      it, is the same section split across batches: the two are merged.
    - A node lying entirely inside the one before it becomes its child, unless
      it repeats that node's title or one of its children's titles.
    - A node starting inside the one before it is moved to start after it.
    - With fill_gaps, pages between nodes join the preceding node, and the
      first and last nodes are stretched to the range's ends.

    Children are repaired the same way within their parent's pages, without
    gap filling.
    """
    nodes = clip_nodes(nodes, first_page, last_page)
    nodes.sort(key=lambda n: (n.start_index, -n.end_index))

    result: List[PageNode] = []
    for node in nodes:
        prev = result[-1] if result else None
        if prev is None:
            result.append(node)
            continue

        same_title = _title_key(node.title) == _title_key(prev.title)
        if same_title and node.start_index <= prev.end_index + 1:
            prev.end_index = max(prev.end_index, node.end_index)
            prev.summary = _merge_summaries(prev.summary, node.summary)
            prev.nodes.extend(node.nodes)
            continue

        if node.start_index <= prev.end_index:
            if node.start_index == prev.start_index and node.end_index == prev.end_index:
                # Two descriptions of the same pages (typically "Header and
                # Subject" plus the body on page 1): keep both titles and summaries.
                if not same_title:
                    _combine(prev, node)
                prev.nodes.extend(node.nodes)
                continue
            if node.end_index <= prev.end_index:
                child_titles = {_title_key(child.title) for child in prev.nodes}
                if not same_title and _title_key(node.title) not in child_titles:
                    prev.nodes.append(node)
                continue
            node.start_index = prev.end_index + 1
            node.nodes = clip_nodes(node.nodes, node.start_index, node.end_index)

        result.append(node)

    if fill_gaps and result:
        result[0].start_index = first_page
        for prev, node in zip(result, result[1:]):
            if node.start_index > prev.end_index + 1:
                prev.end_index = node.start_index - 1
        result[-1].end_index = max(result[-1].end_index, last_page)

        # Filling a gap can make two same-title sections adjacent (e.g. a header
        # on page 1 and its continuation on pages 3-4, with page 2 unlabelled).
        merged: List[PageNode] = []
        for node in result:
            prev = merged[-1] if merged else None
            if prev and _title_key(prev.title) == _title_key(node.title):
                prev.end_index = node.end_index
                prev.summary = _merge_summaries(prev.summary, node.summary)
                prev.nodes.extend(node.nodes)
            else:
                merged.append(node)
        result = merged

    for node in result:
        if node.nodes:
            # A child repeating its parent's title restates the parent; keep only
            # its own children.
            key = _title_key(node.title)
            flattened: List[PageNode] = []
            for child in node.nodes:
                if _title_key(child.title) == key:
                    flattened.extend(child.nodes)
                else:
                    flattened.append(child)
            node.nodes = clean_structure(
                flattened, node.end_index, node.start_index, fill_gaps=False
            )
            # A single child spanning the whole parent is another description of
            # the same pages: fold its title and summary into the parent.
            if (
                len(node.nodes) == 1
                and node.nodes[0].start_index == node.start_index
                and node.nodes[0].end_index == node.end_index
                and not node.nodes[0].nodes
            ):
                _combine(node, node.nodes[0])
                node.nodes = []
    return result
