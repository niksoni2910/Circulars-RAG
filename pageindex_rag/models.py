"""Pydantic data models for PageIndex trees, circular metadata, and RAG results."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text content for a single physical PDF page (1-based)."""

    page_number: int = Field(..., ge=1, description="1-based physical page number")
    text: str = Field(default="", description="Extracted text on this page")
    ocr_used: bool = Field(default=False, description="Whether Tesseract OCR fallback was applied")
    table_count: int = Field(default=0, ge=0, description="Number of native PDF tables converted to Markdown")
    extraction_warnings: List[str] = Field(
        default_factory=list,
        description="Quality flags raised during extraction (e.g. sparse_text, suspect_ocr_currency)",
    )


class PageNode(BaseModel):
    """A node in a document's hierarchical PageIndex tree."""

    node_id: str = Field(..., description="Unique hierarchical node ID (e.g. '0001', '0001.1')")
    title: str = Field(..., description="Section or heading title")
    start_index: int = Field(..., ge=1, description="1-based start page number")
    end_index: int = Field(..., ge=1, description="1-based end page number")
    summary: str = Field(default="", description="Concise summary of this section")
    nodes: List["PageNode"] = Field(default_factory=list, description="Child section nodes")

    def to_skeleton(self) -> Dict[str, Any]:
        """Return lightweight tree representation for LLM reasoning."""
        data: Dict[str, Any] = {
            "node_id": self.node_id,
            "title": self.title,
            "start_index": self.start_index,
            "end_index": self.end_index,
        }
        if self.summary:
            data["summary"] = self.summary
        if self.nodes:
            data["nodes"] = [child.to_skeleton() for child in self.nodes]
        return data


class CircularMetadata(BaseModel):
    """Metadata specific to NPCI / regulatory circulars."""

    doc_id: str = Field(..., description="Unique document identifier (filename stem slug)")
    filename: str = Field(..., description="Original PDF filename")
    product: str = Field(default="", description="NPCI product: 'upi' or 'rupay'")
    circular_number: str = Field(default="", description="e.g. NPCI/UPI/OC No. 192/2023-24")
    date: str = Field(default="", description="Issue date extracted from circular")
    financial_year: str = Field(
        default="",
        description='Indian financial year (April to March), e.g. "FY 2025-26"; see financial_year.py',
    )
    subject: str = Field(default="", description="Circular subject / title")
    page_count: int = Field(default=0, ge=0)
    doc_description: str = Field(default="", description="High-level document summary")
    archive: str = Field(default="", description="Zip download this PDF was unpacked from, if any")
    ocr_page_count: int = Field(default=0, ge=0, description="Number of pages read with OCR")
    table_count: int = Field(default=0, ge=0, description="Number of extracted Markdown tables")
    flagged_pages: List[int] = Field(
        default_factory=list,
        description="1-based physical pages with extraction or OCR warnings",
    )


class DocumentTree(BaseModel):
    """Complete PageIndex artifact for a single circular PDF."""

    metadata: CircularMetadata
    structure: List[PageNode] = Field(default_factory=list)
    pages: List[PageContent] = Field(default_factory=list)
    indexed_at: str = Field(default="")
    indexing_mode: str = Field(default="llm", description="'llm' or 'heuristic'")

    def get_tree_skeleton(self) -> List[Dict[str, Any]]:
        return [node.to_skeleton() for node in self.structure]

    def get_pages_text(self, start_page: int, end_page: int) -> List[PageContent]:
        return [p for p in self.pages if start_page <= p.page_number <= end_page]

    def find_node(self, node_id: str) -> Optional[PageNode]:
        def _search(nodes: List[PageNode]) -> Optional[PageNode]:
            for node in nodes:
                if node.node_id == node_id:
                    return node
                found = _search(node.nodes)
                if found:
                    return found
            return None

        return _search(self.structure)


class CatalogEntry(BaseModel):
    """Document metadata stored on a corpus-tree leaf for routing."""

    doc_id: str
    filename: str
    product: str = ""
    circular_number: str = ""
    date: str = ""
    financial_year: str = ""  # e.g. "FY 2025-26", or "Undated"
    subject: str = ""
    topics: List[str] = Field(default_factory=list)
    # Topics chosen by reading the library's agents.md guides when the circular was
    # indexed (library.py). When set, they are its topics; when empty, the keyword
    # lists in topics.py decide.
    routed_topics: List[str] = Field(default_factory=list)
    page_count: int = 0
    doc_description: str = ""
    indexing_mode: str = "llm"
    ocr_page_count: int = 0
    table_count: int = 0
    flagged_pages: List[int] = Field(default_factory=list)
    # Set for a PDF from a zip download (see archives.py). A PDF in the zip with no
    # circular number of its own, such as an annexure or user manual, is attached
    # to the zip's circular: its number and doc_id are stored here.
    archive: str = ""
    attached_to: str = ""
    attached_to_doc_id: str = ""
    # Circulars of the same number family (OC 94 and its addendum OC 94A, or two
    # addenda of one circular) or named by number in the subject, newest first.
    # Set from the catalog on every save (catalog.py); read at retrieval, where a
    # chosen circular brings its linked ones with it.
    linked_doc_ids: List[str] = Field(default_factory=list)
    # Other financial years of the same yearly document (the RuPay insurance program and
    # its annexures, for example), newest first; see catalog.link_series. At retrieval
    # the year a question names is read in place of the one chosen.
    series_doc_ids: List[str] = Field(default_factory=list)
    # Subtopics of the topics that are split into subtopics (topics.SUBTOPIC_KEYWORDS),
    # like topics and routed_topics: routed_subtopics are chosen by reading the topic's
    # agents.md guide, and when none are set the keyword lists decide.
    subtopics: List[str] = Field(default_factory=list)
    routed_subtopics: List[str] = Field(default_factory=list)


class RetrievedNode(BaseModel):
    """A tree node selected by PageIndex reasoning retrieval."""

    doc_id: str
    circular_number: str = ""
    filename: str
    node_id: str
    title: str
    start_index: int
    end_index: int
    reason: str = ""


class RetrievalResult(BaseModel):
    """Output of vectorless retrieval: chosen circulars, sections and pages."""

    query: str
    selected_docs: List[Dict[str, Any]] = Field(default_factory=list)
    retrieved_nodes: List[RetrievedNode] = Field(default_factory=list)
    pages_context: List[Dict[str, Any]] = Field(default_factory=list)
    reasoning_trace: Dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    """Final grounded answer with citations and retrieval trace."""

    query: str
    answer: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval: RetrievalResult
    model_used: str = ""
    elapsed_seconds: float = 0.0
