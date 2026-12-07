"""Configuration management for Circulars PageIndex RAG."""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LARGE_CONTEXT_TOKENS = 65536


@dataclass
class LLMConfig:
    """OpenAI-compatible LLM configuration (local Ollama by default)."""

    api_key: str = ""
    base_url: str = "http://localhost:11434/v1"
    model_name: str = "gemma4:e4b"

    index_model_name: Optional[str] = None
    query_model_name: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout: int = 120
    # Context window of the served model (prompt + reply). Ollama defaults to 4096;
    # prompts are sized to fit it.
    context_tokens: int = 4096

    @property
    def effective_index_model(self) -> str:
        return self.index_model_name or self.model_name

    @property
    def effective_query_model(self) -> str:
        return self.query_model_name or self.model_name

    @property
    def is_configured(self) -> bool:
        # Local endpoints (Ollama / vLLM) often accept any non-empty placeholder key
        if "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            return True
        return bool(self.api_key and self.api_key != "your-api-key-here")


@dataclass
class PageIndexConfig:
    """Configuration for PageIndex hierarchical tree construction."""

    max_pages_per_node: int = 5
    add_node_summary: bool = True
    add_doc_description: bool = True


@dataclass
class RetrievalConfig:
    """Configuration for vectorless reasoning retrieval."""

    max_docs_to_retrieve: int = 4
    max_nodes_per_doc: int = 5
    max_total_pages_in_context: int = 20
    enable_targeted_retry: bool = True


@dataclass
class PipelineConfig:
    """Top-level configuration for Circulars PageIndex RAG."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    indexing: PageIndexConfig = field(default_factory=PageIndexConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    input_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "circulars")
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "pageindex")

    def __post_init__(self) -> None:
        if self.llm.context_tokens >= LARGE_CONTEXT_TOKENS and self.retrieval == RetrievalConfig():
            self.retrieval = RetrievalConfig(
                max_docs_to_retrieve=6,
                max_nodes_per_doc=8,
                max_total_pages_in_context=40,
                enable_targeted_retry=self.retrieval.enable_targeted_retry,
            )

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "PipelineConfig":
        """Load configuration from .env file and environment variables."""
        target_env = env_path or (PROJECT_ROOT / ".env")
        if target_env.exists():
            load_dotenv(target_env, override=False)

        llm = LLMConfig(
            api_key=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
            base_url=os.getenv("LLM_BASE_URL", os.getenv("OPENAI_API_BASE", "http://localhost:11434/v1")),
            model_name=os.getenv("LLM_MODEL_NAME", "gemma4:e4b"),
            index_model_name=os.getenv("INDEX_MODEL_NAME") or None,
            query_model_name=os.getenv("QUERY_MODEL_NAME") or None,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
            timeout=int(os.getenv("LLM_TIMEOUT", "120")),
            context_tokens=int(os.getenv("LLM_CONTEXT_TOKENS", "4096")),
        )
        large_context = llm.context_tokens >= LARGE_CONTEXT_TOKENS

        indexing = PageIndexConfig(
            max_pages_per_node=int(os.getenv("MAX_PAGES_PER_NODE", "5")),
            add_node_summary=os.getenv("ADD_NODE_SUMMARY", "true").lower() == "true",
            add_doc_description=os.getenv("ADD_DOC_DESCRIPTION", "true").lower() == "true",
        )

        retrieval = RetrievalConfig(
            max_docs_to_retrieve=int(os.getenv("MAX_DOCS_TO_RETRIEVE", "6" if large_context else "4")),
            max_nodes_per_doc=int(os.getenv("MAX_NODES_PER_DOC", "8" if large_context else "5")),
            max_total_pages_in_context=int(
                os.getenv("MAX_TOTAL_PAGES_IN_CONTEXT", "40" if large_context else "20")
            ),
            enable_targeted_retry=os.getenv("ENABLE_TARGETED_RETRY", "true").lower() == "true",
        )

        input_dir = Path(os.getenv("INPUT_DIR", "circulars"))
        if not input_dir.is_absolute():
            input_dir = PROJECT_ROOT / input_dir

        output_dir = Path(os.getenv("OUTPUT_DIR", "outputs/pageindex"))
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

        return cls(
            llm=llm,
            indexing=indexing,
            retrieval=retrieval,
            input_dir=input_dir,
            output_dir=output_dir,
        )
