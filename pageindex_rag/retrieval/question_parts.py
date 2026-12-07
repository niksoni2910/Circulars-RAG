"""Splitting a compound question and merging what each part found."""

import logging
import re
from typing import Any, Dict, List

from ..models import RetrievalResult

logger = logging.getLogger(__name__)


# A compound question is routed one part at a time, so that one part does not take
# every topic and circular choice. The pattern only decides whether to ask the model.
MAX_QUESTION_PARTS = 3
MAX_DOCS_PER_PART = 3
_MAYBE_COMPOUND_RE = re.compile(
    r",\s*and\b|;|\?.+\?|\band\s+(?:also\s+)?(?:(?:from|by|to|on|until|in|with|for)\s+)?"
    r"(?:what|how|when|who|which|why|where)\b",
    re.IGNORECASE | re.DOTALL,
)
SPLIT_PROMPT = """You split a user question about NPCI UPI and RuPay circulars into its separate questions.
Split only when it asks about unrelated things that different circulars would answer. Keep it whole
when its parts are about one thing (a limit and its effective date, a comparison, a before and after).
Write each part so it can be understood on its own: keep product names, circular numbers, scheme
names and years it depends on. Add nothing the question does not say.

Return ONLY valid JSON:
{"questions": ["first question", "second question"]}"""


class QuestionPartsMixin:
    """Part of VectorlessRetriever: splitting a compound question and merging what each part found."""

    def _split_question(self, query: str) -> List[str]:
        """The separate questions in a compound one, else the question itself."""
        if not _MAYBE_COMPOUND_RE.search(query):
            return [query]
        try:
            result = self.llm.chat_json(
                messages=[{"role": "system", "content": SPLIT_PROMPT}, {"role": "user", "content": query}],
                model=self.config.llm.effective_query_model,
            )
        except Exception as exc:
            logger.warning("Splitting the question failed (%s); reading it whole", exc)
            return [query]
        found = result.get("questions") if isinstance(result, dict) else None
        if not isinstance(found, list):
            return [query]
        parts = [part.strip() for part in found if isinstance(part, str) and part.strip()]
        return parts if 2 <= len(parts) <= MAX_QUESTION_PARTS else [query]

    def _merge_parts(self, query: str, parts: List[str], results: List[RetrievalResult]) -> RetrievalResult:
        """One result for the whole question, taking from each part in turn."""
        def in_turn(lists, key):
            merged: Dict[Any, Any] = {}
            for rank in range(max((len(items) for items in lists), default=0)):
                for items in lists:
                    if rank < len(items):
                        merged.setdefault(key(items[rank]), items[rank])
            return list(merged.values())

        selected_docs = in_turn([r.selected_docs for r in results], lambda d: d["doc_id"])
        nodes = in_turn([r.retrieved_nodes for r in results], lambda n: (n.doc_id, n.node_id))

        # Each part's pages by circular; the circulars are then taken from each part
        # in turn, and fit_pages takes their pages in turn.
        per_part: List[List[List[Dict[str, Any]]]] = []
        for result in results:
            by_doc: Dict[str, List[Dict[str, Any]]] = {}
            for page in result.pages_context:
                by_doc.setdefault(page["doc_id"], []).append(page)
            per_part.append(list(by_doc.values()))
        doc_pages: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for rank in range(max((len(docs) for docs in per_part), default=0)):
            for docs in per_part:
                if rank < len(docs):
                    for page in docs[rank]:
                        doc_pages.setdefault(page["doc_id"], {}).setdefault(page["page_number"], page)
        pages_context = self._pack_pages_context(query, [list(pages.values()) for pages in doc_pages.values()])

        traces = [r.reasoning_trace for r in results]
        navigation: Dict[str, Any] = {}
        for trace in traces:
            for name, values in trace.get("navigation", {}).items():
                known = navigation.setdefault(name, [])
                known.extend(v for v in values if v not in known)
        stage2: Dict[str, Any] = {}
        for trace in traces:
            stage2.update(trace.get("stage2_tree_search", {}))
        return RetrievalResult(
            query=query,
            selected_docs=selected_docs,
            retrieved_nodes=nodes,
            pages_context=pages_context,
            reasoning_trace={
                "question_parts": parts,
                "navigation": navigation,
                "query_intent": {
                    "kind": "current_rule" if any(
                        t.get("query_intent", {}).get("kind") == "current_rule" for t in traces) else "topic",
                    "compare": any(t.get("query_intent", {}).get("compare") for t in traces),
                },
                "rule_registry": self.catalog.rule_context([d["doc_id"] for d in selected_docs]),
                "stage2_tree_search": stage2,
            },
        )
