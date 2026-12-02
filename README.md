# Circulars PageIndex RAG (Vectorless)

A **vectorless, reasoning-based RAG system** for NPCI UPI and RuPay Circulars using the **PageIndex** paradigm.

Unlike traditional chunk-and-embed RAG (`general_rag_pipeline`), this system uses **zero vector databases, zero embeddings, and zero fixed-size chunking**. Instead, it builds a hierarchical **PageIndex tree** for each circular and uses two-stage LLM reasoning to navigate directly to the exact circular and page(s).

The corpus catalog groups circulars by issue year and inferred topic, using
separate topic vocabularies for UPI and RuPay (for example, mandates and
authentication for UPI, and card benefits, interchange, and issuance for RuPay).
It also resolves circular references to related catalog entries when the
referenced circular number is unambiguous. These labels support routing and
discovery; PageIndex trees and physical PDF pages remain the source of truth for
answers and citations.

## Architecture

```
Indexing (batch_index.py):
  PDF -> PyMuPDF Page Extraction -> Circular Metadata + PageIndex Tree (JSON) -> outputs/pageindex/corpus_tree.json

Querying (query.py / pipeline.py):
  Question
    │
    ▼  Stage 1: CPU shortlist from corpus tree, then local LLM document selection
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

Copy `.env.example` to `.env`. By default, indexing and queries use the local
Gemma 4 E4B model through Ollama. Install Ollama, then download the model:

```bash
cp .env.example .env
ollama pull gemma4:e4b
```

The default settings are `LLM_BASE_URL=http://localhost:11434/v1`,
`LLM_MODEL_NAME=gemma4:e4b`, and `LLM_API_KEY=ollama`. The key is a local
placeholder; Ollama does not require an API key.

Scanned PDFs are read with Tesseract OCR. Install Tesseract with the English
language data; on Windows, the project detects the standard
`C:\Program Files\Tesseract-OCR` installation automatically. Set
`TESSDATA_PREFIX` yourself if it is installed elsewhere.

To use Gemini instead, set `LLM_BASE_URL` to
`https://generativelanguage.googleapis.com/v1beta/openai/`,
`LLM_MODEL_NAME=gemini-2.5-flash`, and `LLM_API_KEY` to your Gemini API key.
OpenAI-compatible providers such as OpenAI and local vLLM remain supported by
setting the corresponding `LLM_BASE_URL`, `LLM_MODEL_NAME`, and `LLM_API_KEY`.

### 3. Download and Index Circulars

Install the optional downloader dependency once with `pip install -e ".[download]"`.

```bash
python download_npci_circulars.py   # fetch new and revised UPI + RuPay circulars
python download_npci_circulars.py --check --product rupay  # preview RuPay only
python batch_index.py --dry-run     # preview the index changes
python batch_index.py --workers 4   # apply them
```

With no `--input-dir`, `batch_index.py` syncs the catalog with `circulars/manifest.csv`:
new and revised circulars are indexed, and withdrawn ones are removed from the
catalog (`--include-withdrawn` keeps them). Other modes:

The downloader stores PDFs under `circulars/<product>/<status>/` and records the
product in `manifest.csv`; older UPI-only manifest rows are treated as UPI.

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
