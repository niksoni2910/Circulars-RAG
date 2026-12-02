# Circulars PageIndex RAG (Vectorless)

A **vectorless, reasoning-based RAG system** for NPCI UPI and RuPay circulars,
built on the **PageIndex** approach.

Most RAG systems split documents into fixed-size chunks and search them with
embeddings. This one uses **no vector database, no embeddings and no fixed-size
chunking**. It builds a hierarchical **PageIndex tree** for each circular, then
uses two stages of LLM reasoning to find the right circular and the exact
page(s) that answer a question.

The corpus catalog groups circulars by issue year and inferred topic. UPI and
RuPay use separate topic lists: mandates and authentication for UPI, for
example, and card benefits, interchange and issuance for RuPay. When a circular
refers to another circular by a number that matches exactly one catalog entry,
the two are linked as related. These labels help route questions; answers and
citations always come from the PageIndex trees and the PDF pages themselves.

## Contents

- [Architecture](#architecture)
- [How Indexing Works](#how-indexing-works)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Index Output](#index-output)
- [Project Layout](#project-layout)
- [Running Tests](#running-tests)
- [Evaluation](#evaluation)
- [Limitations](#limitations)

## Architecture

```
Indexing (batch_index.py), detailed in "How Indexing Works" below:
  PDF -> PyMuPDF page extraction (Tesseract OCR for scanned pages)
      -> circular metadata + PageIndex tree (JSON per circular)
      -> outputs/pageindex/corpus_tree.json (catalog of all circulars)

Querying (query.py / pipeline.py):
  Question
    │
    ▼  Stage 1: Document selection
  CPU shortlist from the corpus tree, then the LLM rates each shortlisted
  circular 0-3; the highest rated (up to 4) go on
    │
    ▼  Stage 2: PageIndex tree search
  The LLM reads each selected circular's tree outline and picks the
  section node(s) and page ranges
    │
    ▼  Stage 3: Grounded synthesis
  Reads the selected PDF pages -> answer with [Circular No., Date, Page] citations
```

Every prompt is sized to fit the model's context window (`LLM_CONTEXT_TOKENS`;
8192 is recommended, see [Choosing the context size](#choosing-the-context-size)).
Stage 1 rates the shortlist in as many calls as needed, Stage 2 shortens node
summaries of very large trees, and Stage 3 passes as many pages as fit, taking
them in turn from each selected circular.

### How the Stage 1 shortlist works

The shortlist runs on the CPU with no LLM call. Each query word is scored
against six fields of every catalog entry, weighted by how rare the word is
across the corpus (IDF):

| Field | Weight |
| --- | --- |
| Circular number and filename | 6.0 |
| Referenced circular numbers | 5.0 |
| Subjects of related circulars | 4.5 |
| Subject | 4.0 |
| Topic labels | 3.0 |
| Summary | 1.0 |

A number in the question that matches a circular number adds a large bonus,
so "What does OC 242 say?" routes straight to that circular.

The top 16 circulars go to the LLM, numbered, and it rates each one: 3 very
likely holds the answer, 2 may hold it (an addendum, another version, a closely
related circular), 1 same area, 0 unrelated. Circulars rated 2 or 3 are kept,
highest first, with shortlist order breaking ties, up to `MAX_DOCS_TO_RETRIEVE`.
Rating every candidate works better with a small model than asking it to pick:
asked to pick, gemma4:e4b often named one or two circulars and stopped. If
nothing is rated 2 or more, up to two circulars rated 1 are used. When a slot
is still free, the top shortlisted circular is added too, since the small model
sometimes rates an obvious match 0. If the LLM call fails, the shortlist order
is used.

If the best shortlist score is weak (confidence below 0.25), the shortlist is
skipped and the LLM rates the whole catalog in batches instead, so recall is
not lost.

## How Indexing Works

`batch_index.py` turns each circular PDF into a PageIndex tree: a table of
contents in which every section names its physical page range and carries a
short summary. Querying later reads these outlines instead of searching chunks.

```mermaid
flowchart TD
    A["circulars/manifest.csv<br/>+ downloaded PDFs"] --> B{"Sync plan<br/>(batch_index.py)"}
    B -- "unchanged" --> Z1["skip"]
    B -- "withdrawn" --> Z2["remove from catalog<br/>(tree file kept)"]
    B -- "same text as an existing tree" --> Z3["reuse that tree<br/>(no LLM calls)"]
    B -- "new or revised" --> C

    subgraph EXTRACT ["1. Read the PDF"]
        C["PyMuPDF: text layer of each page<br/>+ embedded bookmarks (TOC)"] --> D{"page has<br/>fewer than 30 characters?"}
        D -- "yes (scanned)" --> E["Tesseract OCR, 300 dpi<br/>repair ₹ and date ordinals"]
        D -- "no" --> F["use the text layer"]
        E --> G["page texts, 1-based"]
        F --> G
        G --> H["Metadata from page 1:<br/>circular number, date, subject,<br/>referenced circulars, product"]
    end

    H --> I{"How is the<br/>section tree built?"}

    subgraph BUILD ["2. Build the section tree"]
        I -- "PDF has 3+ bookmarks" --> J["bookmarks become sections<br/>LLM writes each summary"]
        I -- "1-2 pages" --> K["one LLM call:<br/>sections, page ranges, summaries,<br/>cleaner metadata"]
        I -- "3+ pages" --> L["LLM reads 2 pages at a time,<br/>continuing the outline;<br/>each reply clipped to its 2 pages"]
        I -- "--no-llm, or the LLM fails" --> M["heuristic: Annexure / numbered<br/>headings, else 5-page windows"]
    end

    K --> N
    L --> N

    subgraph REPAIR ["3. Repair the structure"]
        N["clean_structure: merge repeated titles,<br/>nest contained ranges, trim overlaps,<br/>fill gaps so every page has one section"]
        N --> O["split sections over 5 pages<br/>into page-range children"]
        O --> P["fill missing summaries<br/>from the page text"]
    end

    J --> Q
    M --> Q
    P --> Q["number the nodes 0001, 0001.1, ...<br/>add a circular description if missing"]

    subgraph SAVE ["4. Finish and save"]
        Q --> R[("trees/&lt;doc_id&gt;_tree.json<br/>metadata + sections + page text")]
        Q --> S["catalog entry: topics from subject<br/>and description; link related circulars<br/>by referenced number"]
        S --> T[("corpus_tree.json<br/>year → topic → circular")]
    end
```

**0. Sync plan.** With no `--input-dir`, `batch_index.py` compares
`circulars/manifest.csv` with the catalog. Unchanged circulars are skipped and
withdrawn ones leave the catalog. A PDF whose page text matches a tree built
earlier under another filename reuses that tree. Only new or revised circulars
go through the steps below. `--dry-run` prints the plan without changing
anything.

**1. Read the PDF** (`pdf_extractor.py`). PyMuPDF reads each page's text layer
and the PDF's bookmarks. A page with fewer than 30 characters of text is
treated as scanned and read with Tesseract at 300 dpi; the page images are
OCRed in Tesseract's own line order, which keeps the header line with the
circular number and date. Two OCR misreadings are repaired: "%" before a
number becomes "₹", and stray marks after a day before a month ("07" August",
"2™September") are removed. The circular number, date, subject and the
circulars it refers to are then read from the first page with patterns for
NPCI circular formats; the product (UPI or RuPay) comes from the folder.

**2. Build the section tree** (`tree_indexer.py`). One of four routes:

| Route | When | What it does |
| --- | --- | --- |
| Bookmarks | the PDF has 3 or more bookmarks | Bookmarks become the sections; the LLM writes a summary for each |
| Single pass | 1 or 2 pages | One LLM call returns the sections, their page ranges and summaries, and cleaner metadata and a description of the circular |
| Multi-pass | 3 or more pages | The first 2 pages are read as in a single pass. The LLM then reads 2 pages at a time, shown the previous sections, and continues the outline. Anything it returns outside those 2 pages is discarded |
| Heuristic | `--no-llm`, or an LLM call fails | Sections start at "Annexure" or numbered headings; without them, pages are grouped 5 at a time. Summaries are taken from the page text |

**3. Repair the structure.** A small model often repeats a section in a later
batch, overlaps page ranges or skips pages. `clean_structure` fixes this, so
every page belongs to exactly one top-level section:

- same-title sections that touch or overlap are merged ("Rules" and
  "Rules (continued)" become one section);
- two sections with the same pages but different titles are combined, keeping
  both titles and summaries;
- a section that lies inside the previous one becomes its child;
- a section that starts inside the previous one is trimmed;
- gaps are filled by extending the section before the gap.

Sections longer than `MAX_PAGES_PER_NODE` (5) then get page-range children for
any pages their own children do not cover, so tree search can still point at a
single page of a long annexure. Sections still without a summary get the
start of their page text.

**4. Finish and save** (`catalog.py`). Nodes are numbered (`0001`, `0001.1`,
...) and the tree is written to `trees/<doc_id>_tree.json` with the full text
of every page. The circular's catalog entry gets topic labels from its subject
and description (separate topic lists for UPI and RuPay) and is linked to any
circular it refers to whose number matches exactly one catalog entry.
`corpus_tree.json` groups all entries by issue year, then topic:

```
corpus_tree.json
├── year_group  "Circulars issued in Undated"   (no date found on page 1)
├── year_group  "Circulars issued in 2026"
│   ├── topic_group  "Authentication & security"
│   │   └── document  OC 226A: Enhancement of Transaction Limit for On-Device Biometric ...
│   ├── topic_group  "Limits & transaction categories"
│   │   ├── document  OC 226A: Enhancement of Transaction Limit for On-Device Biometric ...
│   │   └── ...
│   └── topic_group  "Merchant acceptance & QR"
│       └── document  OC 242: UPI Vyapaar Saksham Scheme ...
└── year_group  "Circulars issued in 2025"
    └── ...
```

A circular with several topics appears under each of them, as OC 226A does
above. Stage 1 reads this catalog; Stage 2 and the answer step read the tree
files.

## Requirements

- **Python 3.10 or later**
- **Ollama** with the `gemma4:e4b` model (the default LLM), or an API key for
  Gemini or another OpenAI-compatible provider
- **Tesseract OCR** with English language data, for scanned PDFs
- **Google Chrome**, only for downloading circulars (`download_npci_circulars.py`)

## Quick Start

Commands are shown for Windows PowerShell, with the macOS/Linux equivalent
where it differs.

### 1. Create the virtual environment and install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

On macOS/Linux, activate with `source .venv/bin/activate`.

To also download circulars or run tests, install the optional extras:

```powershell
pip install -e ".[download,dev]"
```

### 2. Configure the LLM (`.env`)

```powershell
Copy-Item .env.example .env
ollama pull gemma4:e4b
```

On macOS/Linux, use `cp .env.example .env`.

By default, indexing and queries use the local Gemma 4 E4B model through
Ollama: `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL_NAME=gemma4:e4b`
and `LLM_API_KEY=ollama`. The key is a placeholder; Ollama does not check it.

**Give the model an 8K context (recommended).** Ollama serves every model with
a 4096-token context unless told otherwise, although gemma4:e4b supports
131072. At 4096 the answer step only sees about four pages. Create a copy of
the model with an 8192-token context; it shares the original's weights, so it
takes no extra disk space. Save a file named `Modelfile` containing:

```
FROM gemma4:e4b
PARAMETER num_ctx 8192
```

Then create the model and point `.env` at it:

```powershell
ollama create gemma4-e4b-8k -f Modelfile
```

```
LLM_MODEL_NAME=gemma4-e4b-8k
LLM_CONTEXT_TOKENS=8192
```

`LLM_CONTEXT_TOKENS` must match the context the model is served with: the
pipeline sizes every prompt to fit it. Alternatively, raise the context length
in Ollama's own settings (or set `OLLAMA_CONTEXT_LENGTH` before starting
Ollama) and set only `LLM_CONTEXT_TOKENS`.

**To use Gemini instead**, set:

```
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL_NAME=gemini-2.5-flash
LLM_API_KEY=<your Gemini API key>
```

Other OpenAI-compatible providers, such as OpenAI or a local vLLM server, work
the same way through `LLM_BASE_URL`, `LLM_MODEL_NAME` and `LLM_API_KEY`.

**OCR:** on Windows, the project finds Tesseract automatically if it is
installed in `C:\Program Files\Tesseract-OCR` or
`C:\Program Files (x86)\Tesseract-OCR`. If it is installed elsewhere, set
`TESSDATA_PREFIX` to its `tessdata` folder.

### 3. Download circulars

```powershell
python download_npci_circulars.py                           # fetch new and revised UPI + RuPay circulars
python download_npci_circulars.py --check --product rupay   # report what is new for RuPay; change nothing
```

The NPCI site refuses plain HTTP clients, so the downloader opens a visible
Chrome window and makes its requests from there. Keep the window open until
the script finishes.

Downloaded PDFs are stored under `circulars/<product>/<status>/`, where status
is `current`, `consolidated` or `withdrawn`. Every circular is recorded in
`circulars/manifest.csv` with its product and status; older manifest rows
without a product are treated as UPI. Each run that downloads something also
copies the new PDFs into `updates/<date-time>/`.

### 4. Index circulars

```powershell
python batch_index.py --dry-run     # show what would change
python batch_index.py --workers 4   # apply the changes
```

With no `--input-dir`, `batch_index.py` **syncs the catalog with
`circulars/manifest.csv`**: new and revised circulars are indexed, and
withdrawn ones are removed from the catalog (their tree files stay on disk;
`--include-withdrawn` keeps them searchable). Trees already built under an
older filename are reused when the page text matches, so renamed files cost no
LLM calls. Before changing the catalog, it saves a copy as
`corpus_tree.json.bak`.

Other ways to run it:

```powershell
# Index the 5 sample circulars in test_files/ (a quick first run)
python batch_index.py --input-dir test_files

# Build trees from document structure only, with no LLM calls (offline)
python batch_index.py --no-llm
```

| Option | Effect |
| --- | --- |
| `--input-dir DIR` | Index every PDF in `DIR` instead of syncing with the manifest |
| `--output-dir DIR` | Write trees somewhere other than `outputs/pageindex` |
| `--workers N` | Index `N` circulars at a time (default 1) |
| `--limit N` | Process at most `N` PDFs |
| `--force` | Re-index PDFs that already have a tree |
| `--no-llm` | Build heuristic trees without calling the LLM |
| `--dry-run` | Sync mode: show the changes without making them |
| `--include-withdrawn` | Sync mode: keep withdrawn circulars searchable |
| `--verbose` | Print debug logs |

### 5. Ask questions

```powershell
# One question, with the Stage 1 and Stage 2 reasoning shown
python query.py "What is the maximum UPI inward credit limit for P2PM merchants?" --show-trace

# Interactive chat
python query.py --show-trace

# Full result as JSON, for scripts
python query.py "What is UPI Vyapaar Saksham?" --json
```

### 6. Python API

```python
from pipeline import create_pipeline

rag = create_pipeline()

# Index one PDF (batch_index.py is the usual way to index many)
rag.index_pdf(
    "test_files/UPI - OC 242 - FY 26-27 - UPI Vyapaar Saksham Scheme for "
    "Promoting UPI Acceptance among Small Merchants_4484.pdf"
)

result = rag.query("What are the P2PM inward credit limits?")
print(result.answer)
for c in result.citations:
    print(c["circular_number"], c["date"], "page", c["page_number"])
```

`result` is a `QueryResult` with these fields:

| Field | Contents |
| --- | --- |
| `answer` | The grounded answer text |
| `citations` | One entry per page placed in context: `doc_id`, `circular_number`, `date`, `filename`, `page_number` |
| `retrieval` | Selected circulars, selected tree nodes, page text and the reasoning trace |
| `model_used` | The model that wrote the answer |
| `elapsed_seconds` | Time taken |

## Configuration

All settings are read from `.env` or from environment variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL_NAME` | `gemma4:e4b` | Model for indexing and querying (`gemma4-e4b-8k` recommended, see Quick Start step 2) |
| `LLM_API_KEY` | *(empty)* | API key; any value works for a localhost endpoint |
| `INDEX_MODEL_NAME` | `LLM_MODEL_NAME` | Separate model for indexing |
| `QUERY_MODEL_NAME` | `LLM_MODEL_NAME` | Separate model for querying |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_MAX_TOKENS` | `4096` | Maximum tokens per LLM response |
| `LLM_TIMEOUT` | `120` | Seconds before an LLM call times out |
| `LLM_CONTEXT_TOKENS` | `4096` | Context window of the served model; prompts are sized to fit it (8192 recommended) |
| `MAX_PAGES_PER_NODE` | `5` | Largest page span for one tree node |
| `ADD_NODE_SUMMARY` | `true` | Write a summary for each tree node |
| `ADD_DOC_DESCRIPTION` | `true` | Write a summary for each circular |
| `MAX_DOCS_TO_RETRIEVE` | `4` | Circulars chosen in Stage 1 |
| `MAX_NODES_PER_DOC` | `5` | Tree nodes chosen per circular in Stage 2 |
| `MAX_TOTAL_PAGES_IN_CONTEXT` | `20` | Most pages passed to Stage 3 (fewer when they do not fit the context) |
| `INPUT_DIR` | `circulars` | Folder of circular PDFs |
| `OUTPUT_DIR` | `outputs/pageindex` | Folder for trees and the catalog |
| `TESSDATA_PREFIX` | *(detected on Windows)* | Tesseract language data folder |

`OPENAI_API_KEY` and `OPENAI_API_BASE` are also accepted in place of
`LLM_API_KEY` and `LLM_BASE_URL`.

`MAX_TOKENS_PER_NODE` and `TOC_CHECK_PAGES` appear in `.env.example` and are
loaded, but no indexing code uses them yet.

## Index Output

```
outputs/pageindex/
├── corpus_tree.json        # catalog of every indexed circular, used for Stage 1
├── corpus_tree.json.bak    # copy saved before the last sync changed the catalog
└── trees/
    └── <doc_id>_tree.json  # one PageIndex tree per circular
```

Each tree file holds the circular's metadata (number, date, subject, product,
referenced circulars, description), its section tree, and the text of every
page. This is the first section node of the OC 242 tree:

```json
{
  "node_id": "0001",
  "title": "Circular Header and Subject Introduction",
  "start_index": 1,
  "end_index": 1,
  "summary": "NPCI introduces the 'UPI Vyapaar Saksham Scheme' to boost UPI acceptance among small merchants, focusing on specific geographical areas. ...",
  "nodes": []
}
```

`start_index` and `end_index` are 1-based physical PDF page numbers, which is
what citations refer to.

## Project Layout

```
batch_index.py               # index circulars / sync the catalog with the manifest
query.py                     # command-line questions and chat
eval.py                      # measure each pipeline stage against eval/questions.jsonl
pipeline.py                  # Python API (create_pipeline)
download_npci_circulars.py   # download new and revised circulars from NPCI
pageindex_rag/
├── config.py                # .env loading and defaults
├── pdf_extractor.py         # page text extraction and OCR
├── tree_indexer.py          # PageIndex tree building
├── catalog.py               # corpus tree, shortlist, related circulars
├── topics.py                # UPI and RuPay topic lists
├── manifest_sync.py         # sync plan from circulars/manifest.csv
├── retriever.py             # Stage 1 and Stage 2
├── answerer.py              # Stage 3 answer and citations
├── evaluation.py            # evaluation scoring
├── llm_client.py            # OpenAI-compatible client
└── models.py                # data models
eval/questions.jsonl         # evaluation questions with expected circulars and pages
circulars/                   # downloaded PDFs and manifest.csv
test_files/                  # 5 sample circulars
tests/                       # pytest suite
```

## Running Tests

```powershell
pip install -e ".[dev]"
python -m pytest
```

## Evaluation

`eval/questions.jsonl` holds questions whose answers are known, each naming the
circular(s) and page(s) that answer it and the facts a correct answer must
state. `eval.py` runs them through the pipeline and scores each stage
separately, so a wrong answer can be traced to the stage that caused it:

| Stage | Counts as a hit when |
| --- | --- |
| Stage 1a, CPU shortlist | an expected circular is in the top 16 |
| Stage 1, document selection | an expected circular is among those the LLM selected |
| Stage 2, tree search | a selected section covers an expected page |
| Context | an expected page was among the pages passed to the answer step |
| Generated | the LLM wrote an answer; a fallback dump of retrieved pages does not count |
| Answer | the LLM wrote an answer and every required fact appears in it |
| Citation | a citation names an expected circular and page |

```powershell
python eval.py --check-sources      # check every required fact is on its expected page (no LLM)
python eval.py --mode shortlist     # CPU shortlist only, takes seconds
python eval.py --mode retrieval     # + Stage 1 and Stage 2
python eval.py                      # all stages, about 3-5 s per question on gemma4:e4b (RTX 5080)
python eval.py --ids upi-biometric-limit --mode full
python eval.py --tag year_specific
```

Each run writes `outputs/eval/<date-time>/results.jsonl` (one row per
question, including the answer) and `summary.json`. The console ends with the
hit rate per stage and, for each failed question, the earliest stage that
failed. That stage is where to look first.

**Adding questions.** Each line is one JSON object:

```json
{"id": "rupay-autopay-afa-limit",
 "question": "What is the RuPay AutoPay limit per transaction for recurring transactions without additional factor of authentication after the 2022 enhancement?",
 "expected": [{"doc_id": "RuPay_I_OC015_I_FY_22_23_I_Circular_RuPay_AutoPay_AFA_Limit_enhancemen_2c0a3249", "pages": [1]}],
 "must_include": [["15000"]],
 "tags": ["limit"],
 "reviewed": false}
```

- `expected` lists every circular that answers the question, such as both
  copies of a circular indexed twice. Any one of them counts.
- `must_include` lists required facts. Each inner list holds acceptable
  wordings. Matching ignores case, commas in numbers, ordinal suffixes
  ("1st"), and "₹" vs "Rs", and matches whole words only, so `10000` does not
  match `210000`.
- `doc_id` is the circular's id in `corpus_tree.json`; page numbers are
  physical PDF pages.
- Set `reviewed` to `true` once someone has checked the question against the
  PDF. The current questions were drafted from the indexed page text and are
  all unreviewed.
- Tag a question `ocr_symbol` when the indexed text garbles the fact (for
  example, the rupee sign read as "2"). `--check-sources` then lists it as a
  known difference, not an error.

Run `python eval.py --check-sources` after re-indexing: a re-indexed circular
can get a new `doc_id` or different page text.

### Choosing the context size

The 52 questions were run with gemma4:e4b served at three context sizes, with
the same code and index (December 2026, RTX 5080 16 GB):

| | 4096 | 8192 | 16384 |
| --- | --- | --- | --- |
| Stage 1 selected an expected circular | 50/52 | 50/52 | 50/52 |
| Expected page reached the answer step | 48/52 | 48/52 | 48/52 |
| Correct answers | 50/52 | **51/52** | **51/52** |
| Mean / slowest seconds per question | 3.5 / 13.7 | 3.5 / 13.6 | 3.6 / 13.8 |
| Pages given to the answer step, mean / most | 3.8 / 7 | 5.3 / 20 | 5.6 / 20 |
| Model memory reported by `ollama ps` | 394 MB | 542 MB | 559 MB |

8192 is the recommended setting: it matched 16384 on every question, at the
same speed. The one question 4096 got wrong needs pages 8 and 20 of OC 242,
and at 4096 only three pages fit. A larger context costs little memory or time
here, so use 16384 if you raise `MAX_TOTAL_PAGES_IN_CONTEXT` or ask questions
whose answers span many pages. Re-run this comparison when the question set
grows: a one-question difference on 52 questions is within noise.

The remaining wrong answer at every size, RuPay AutoPay pre-debit
notification, fails at the CPU shortlist, which never finds its circular.

## Limitations

- **Superseded rules are not resolved automatically.** Stage 1 is told to rate
  addendums together with the circular they amend, but nothing in the index
  records which rule replaced which, or from what date. Check the dates in the
  citations when circulars disagree.
- **Citations list every page given to the model**, not only the pages the
  answer relied on.
- **Tables are read as plain page text.** Limits and fees inside tables,
  especially tables split across pages, can be misread.
- **OCR quality varies** on scanned circulars, and low-quality pages are not
  flagged. Tesseract's English data has no "₹": a "₹" read as "%" before a
  number is repaired, but one read as "2" or "Z" is not (for example "₹10,000"
  can appear as "210,000"). Adding Tesseract's Hindi data (`hin`) may help;
  this has not been tested.
- **The answer step sees a limited number of pages**: about 4 at Ollama's
  default 4096-token context, about 5 on average at the recommended 8192 (more
  when pages are short), and at most
  `MAX_TOTAL_PAGES_IN_CONTEXT` (20). Pages are taken in turn from each selected
  circular, so an answer spread over many pages of one long circular can still
  miss a page. See [Choosing the context size](#choosing-the-context-size).
- **A small local model can pick the wrong circular** when a question is vague.
  `--show-trace` shows which stage went wrong; a larger `QUERY_MODEL_NAME`
  helps.
