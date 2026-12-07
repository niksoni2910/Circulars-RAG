"""Building a tree without the LLM, from the table of contents."""

import re
from typing import List, Any, Tuple

from ..models import PageContent, PageNode, CircularMetadata


class HeuristicTreeMixin:
    """Part of PageIndexTreeBuilder: building a tree without the LLM, from the table of contents."""

    def _build_heuristic(
        self,
        pages: List[PageContent],
        toc: List[List[Any]],
        metadata: CircularMetadata,
    ) -> List[PageNode]:
        page_count = len(pages)
        if toc:
            nodes = self._toc_to_nodes(toc, page_count)
            nodes = self._split_large_nodes(nodes, pages)
            self._fill_extractive_summaries(nodes, pages)
            return nodes

        # Detect major headings / annexures across pages
        heading_markers: List[Tuple[int, str]] = []
        annexure_re = re.compile(r"^(Annexure\s*[-–:]?\s*[A-Z0-9]+.*|Subject\s*[:\-].+)", re.IGNORECASE)
        numbered_re = re.compile(r"^(\d+\.\s+[A-Z][A-Za-z0-9 ,/\-()]{4,80})$")

        for p in pages:
            for line in p.text.splitlines():
                s = line.strip()
                if not s or len(s) > 120:
                    continue
                if annexure_re.match(s) or numbered_re.match(s):
                    heading_markers.append((p.page_number, s))
                    break  # max 1 primary marker per page for clean top-level nodes

        if len(heading_markers) >= 2:
            nodes: List[PageNode] = []
            # Ensure page 1 is covered if first marker is after page 1
            if heading_markers[0][0] > 1:
                nodes.append(
                    PageNode(
                        node_id="tmp",
                        title=metadata.subject or "Circular Header & Overview",
                        start_index=1,
                        end_index=heading_markers[0][0] - 1,
                    )
                )
            for idx, (pg, title) in enumerate(heading_markers):
                next_pg = heading_markers[idx + 1][0] - 1 if idx + 1 < len(heading_markers) else page_count
                end_pg = max(pg, next_pg)
                nodes.append(PageNode(node_id="tmp", title=title, start_index=pg, end_index=end_pg))
            nodes = self._split_large_nodes(nodes, pages)
            self._fill_extractive_summaries(nodes, pages)
            return nodes

        # Fallback: page-window grouping (respecting max_pages_per_node)
        step = max(1, self.config.indexing.max_pages_per_node)
        nodes = []
        for start in range(1, page_count + 1, step):
            end = min(page_count, start + step - 1)
            title = metadata.subject if start == 1 else f"{metadata.subject} (Pages {start}-{end})"
            nodes.append(PageNode(node_id="tmp", title=title, start_index=start, end_index=end))
        self._fill_extractive_summaries(nodes, pages)
        return nodes

    def _toc_to_nodes(self, toc: List[List[Any]], page_count: int) -> List[PageNode]:
        """Convert PyMuPDF flat TOC [[level, title, page], ...] into nested PageNodes."""
        if not toc:
            return []

        flat_entries = []
        for level, title, page in toc:
            pg = max(1, min(page_count, int(page)))
            flat_entries.append((int(level), str(title).strip() or f"Page {pg}", pg))

        # Compute end_index for each entry based on next entry at same or higher level
        enriched = []
        for i, (lvl, title, start_pg) in enumerate(flat_entries):
            end_pg = page_count
            for j in range(i + 1, len(flat_entries)):
                next_lvl, _, next_pg = flat_entries[j]
                if next_lvl <= lvl:
                    end_pg = max(start_pg, next_pg - 1) if next_pg > start_pg else start_pg
                    break
            enriched.append((lvl, title, start_pg, end_pg))

        root_nodes: List[PageNode] = []
        stack: List[Tuple[int, PageNode]] = []
        for lvl, title, start_pg, end_pg in enriched:
            node = PageNode(node_id="tmp", title=title, start_index=start_pg, end_index=end_pg)
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            if stack:
                stack[-1][1].nodes.append(node)
            else:
                root_nodes.append(node)
            stack.append((lvl, node))

        return root_nodes

    def _split_large_nodes(self, nodes: List[PageNode], pages: List[PageContent]) -> List[PageNode]:
        max_p = self.config.indexing.max_pages_per_node
        result: List[PageNode] = []
        for node in nodes:
            if node.nodes:
                node.nodes = self._split_large_nodes(node.nodes, pages)
                if (node.end_index - node.start_index + 1) > max_p:
                    # Pages of a large section that no child covers get their own
                    # page-range children, so tree search can still single them out.
                    covered = {
                        p for child in node.nodes for p in range(child.start_index, child.end_index + 1)
                    }
                    run: List[int] = []
                    for p in range(node.start_index, node.end_index + 2):
                        if p <= node.end_index and p not in covered and len(run) < max_p:
                            run.append(p)
                            continue
                        if run:
                            node.nodes.append(
                                PageNode(
                                    node_id="tmp",
                                    title=f"{node.title} (pp. {run[0]}-{run[-1]})",
                                    start_index=run[0],
                                    end_index=run[-1],
                                )
                            )
                        run = [p] if p <= node.end_index and p not in covered else []
                    node.nodes.sort(key=lambda child: (child.start_index, child.end_index))
                result.append(node)
            elif (node.end_index - node.start_index + 1) > max_p:
                # Split leaf node into child page-range subnodes
                for s in range(node.start_index, node.end_index + 1, max_p):
                    e = min(node.end_index, s + max_p - 1)
                    node.nodes.append(
                        PageNode(
                            node_id="tmp",
                            title=f"{node.title} (pp. {s}-{e})",
                            start_index=s,
                            end_index=e,
                        )
                    )
                result.append(node)
            else:
                result.append(node)
        return result
