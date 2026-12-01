# Circulars PageIndex RAG (Vectorless)

A **vectorless, reasoning-based RAG system** for NPCI UPI Circulars using the **PageIndex** paradigm.

Unlike traditional chunk-and-embed RAG (`general_rag_pipeline`), this system uses **zero vector databases, zero embeddings, and zero fixed-size chunking**. Instead, it builds a hierarchical **PageIndex tree** for each circular and uses two-stage LLM reasoning to navigate directly to the exact circular and page(s).

## Architecture

```
Indexing (batch_index.py):
  PDF -> PyMuPDF Page Extraction -> Circular Metadata + PageIndex Tree (JSON) -> outputs/pageindex/catalog.json

Querying (query.py / pipeline.py):
  Question
    │
    ▼  Stage 1: Document-Level Reasoning (over catalog.json)
  Selects relevant Circular(s) + Addendums
    │
    ▼  Stage 2: PageIndex Tree Search (over each circular's tree skeleton)
  Selects exact Section Node(s) & Page Ranges
    │
    ▼  Stage 3: Grounded Synthesis
  Reads exact physical PDF pages -> Answer with [Circular No., Date, Page] citations
```

## Quick Start

### 1. Activate Virtual Environment

```bash
source .venv/bin/activate
```

### 2. Configure LLM (`.env`)

Copy `.env.example` to `.env` and configure any OpenAI-compatible provider:

```bash
cp .env.example .env
```

Supported providers:
- **OpenAI**: `LLM_BASE_URL=https://api.openai.com/v1`, `LLM_MODEL_NAME=gpt-4o-mini`, `LLM_API_KEY=sk-...`
- **Google Gemini**: `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `LLM_MODEL_NAME=gemini-2.5-flash`, `LLM_API_KEY=...`
- **Ollama (local)**: `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL_NAME=qwen2.5:14b`, `LLM_API_KEY=ollama`
- **vLLM (local)**: `LLM_BASE_URL=http://localhost:8000/v1`, `LLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct`, `LLM_API_KEY=local`

### 3. Download and Index Circulars

```bash
python download_npci_circulars.py   # fetch new and revised circulars
python batch_index.py --dry-run     # preview the index changes
python batch_index.py --workers 4   # apply them
```

With no `--input-dir`, `batch_index.py` syncs the catalog with `circulars/manifest.csv`:
new and revised circulars are indexed, and withdrawn ones are removed from the
catalog (`--include-withdrawn` keeps them). Other modes:

```bash
# Index the 5 sample circulars first
python batch_index.py --input-dir test_files

# Or build structural heuristic trees offline without LLM calls
python batch_index.py --no-llm
```

### 4. Query Circulars

```bash
# Single question with reasoning trace
python query.py "What is the maximum UPI inward credit limit for P2PM merchants?" --show-trace

# Interactive chat mode
python query.py --show-trace
```

### 5. Python API

```python
from pipeline import create_pipeline

rag = create_pipeline()
rag.index_pdf("circulars/Circular 192...pdf")
result = rag.query("What are the P2PM inward credit limits?")
print(result.answer)
print(result.citations)
```
