# Circulars PageIndex RAG (Vectorless)

A **vectorless RAG system** for NPCI UPI and RuPay circulars that
answers questions by **reading indexes**, the way you use a library: the
catalog tells you which shelf, the shelf list tells you which book, the
book's table of contents tells you which pages.

There is **no vector database, no embeddings, no keyword scoring and no
fixed-size chunking**. Every routing decision is the LLM reading a
markdown guide or a table of contents and choosing from it, so each
choice can be checked by opening the file it was made from:

  -----------------------------------------------------------------------
  Library                             This project
  ----------------------------------- -----------------------------------
  Catalog                             `library/agents.md`: the products
                                      (UPI, RuPay)

  Shelf list                          `library/upi/agents.md`: UPI's
                                      topics

  Shelf                               `library/upi/<topic>/agents.md`:
                                      the topic's circulars, by financial
                                      year, each with its subject and
                                      description

  Table of contents                   the circular's **PageIndex tree**:
                                      sections with page ranges and
                                      summaries

  Pages                               the PDF pages, cited in the answer
  -----------------------------------------------------------------------

Answers and citations always come from the PDF pages themselves.

## Contents

-   [Architecture](#architecture)
-   [How Indexing Works](#how-indexing-works)
-   [Requirements](#requirements)
-   [Quick Start](#quick-start)
-   [Configuration](#configuration)
-   [Index Output](#index-output)
-   [Project Layout](#project-layout)
-   [Running Tests](#running-tests)
-   [Evaluation](#evaluation)
-   [Hallucination Prevention and Evidence
    Verification](#hallucination-prevention-and-evidence-verification)
-   [Limitations](#limitations)

## Architecture

Two parts share nothing but files: the indexer writes the trees and the
`agents.md` guides; the question side only reads them.

    Indexing (batch_index.py), detailed in "How Indexing Works" below:
      PDF -> PyMuPDF page extraction (Tesseract OCR for scanned pages)
          -> circular metadata + PageIndex tree (JSON per circular)
          -> placed in one or two topics by the LLM reading its product's agents.md
          -> outputs/pageindex/catalog.json (one entry per circular)
          -> outputs/pageindex/library/**/agents.md (one guide per folder)

    Querying (query.py / pipeline.py):
      Question
        │
        ▼  1. Product: library/agents.md
      Skipped when the question names UPI or RuPay; otherwise the LLM reads the
      root guide and picks one or both.
        │
        ▼  2. Topic: library/<product>/agents.md
      The LLM reads the product's numbered topics and picks up to two. A topic
      split into subtopics (RuPay insurance, UPI reconciliation) is one more step:
      the LLM reads its subtopics and picks up to two.
        │
        ▼  3. Circulars: library/<product>/<topic>[/<subtopic>]/agents.md, and the term index
      The LLM reads each topic's numbered circular list (in parts when long) and
      picks up to MAX_DOCS_TO_RETRIEVE. It also names terms to look up in the term
      index (section titles and summaries of every circular), and picks from the
      circulars found there that it has not chosen. A circular named by number in
      the question ("OC 39") is taken directly, before these. A yearly document is
      read in the year the question names, else its newest year. Each chosen
      circular brings up to two circulars linked to it by number: its addenda, or
      the circular it amends.
        │
        ▼  4. Sections: each circular's PageIndex tree
      The LLM reads the tree (titles, page ranges, summaries; no page text) and
      picks up to MAX_NODES_PER_DOC sections.
        │
        ▼  5. Answer
      The chosen pages go to the LLM, which answers with [Circular No., p. N]
      citations.

A question costs about 2 + (subtopic steps) + (number of topic-guide
parts) + 2 (term index) + (number of circulars) + 1 LLM calls; with
gemma4:e4b each guide or tree read takes about half a second. Every
prompt is sized to fit the model's context window (`LLM_CONTEXT_TOKENS`;
8192 is recommended, see [Choosing the context
size](#choosing-the-context-size)): a guide drops its example lines
before anything else, a long topic guide is read in parts, a large
tree's summaries are shortened, and the answer step gets as many pages
as fit, taken in turn from each chosen circular.

`query.py --show-trace` prints every guide read, what was chosen there
and why.

### Choosing circulars from a topic guide

A topic guide lists its circulars under financial-year headings,
numbered through the whole file:

``` markdown
### Circulars of FY 2026-27 (April 2026 to March 2027)

1. NPCI/UPI/OC-227A/2026-27 | 10 September 2026 | Addendum to UPI OC 227 — "MyUPI" - AI powered Support for UPI payments (UPI HELP 2.0). This circular introduces 'MyUPI', ... (`UPI_OC_No_227A_FY_2026_27_..._fe4c71ba`)

### Circulars of FY 2025-26 (April 2025 to March 2026)

2. NPCI/UPI/OC/201A/2025-26 | 8 July 2025 | Addendum to NPCI/UPI/2024-25/0C201 - Introduction of "UPI Circle" ...
```

(from `library/upi/upi-lite-circle-123pay/agents.md`)

The LLM answers with the numbers of the circulars to read, best first,
and is told to take an addendum together with the circular it updates
and to prefer the financial year a question names. A guide too long for
one prompt is sent in parts, each with the guide's heading and routing
rules; when the parts together yield more than `MAX_DOCS_TO_RETRIEVE`,
one more call chooses among those. If no topic or circular is chosen,
nothing is retrieved and the answer says so.

**Subtopics.** The two longest topic guides, RuPay insurance (about
31,000 characters) and UPI reconciliation (about 26,000), had to be read
in two parts. They are split into subtopics (`SUBTOPIC_KEYWORDS` in
`topics.py`), one more level of guides:

-   RuPay insurance & cardholder benefits: insurance program circulars;
    claims process (Annexure A); FAQs and benefit tables (Annexure B);
    claim and declaration forms (Annexures C and D); lounge access and
    other card benefits.
-   UPI reconciliation & disputes: chargebacks, dispute rules and
    arbitration; complaints and UDIR (UPI Help); reconciliation,
    declines and deemed transactions; refunds, returns and reversals;
    penalties and compliance.

Each also has an "Other ..." subtopic for circulars that fit none of
these. The topic's guide lists its subtopics like a product guide lists
topics, and each subtopic's guide lists its circulars. Circulars are
placed in subtopics the way they are placed in topics: by the LLM
reading the topic's guide (`--place-subtopics`, and for each new
circular as it is indexed), with keyword lists as the fallback.

**The term index.** A topic guide shows a circular by its subject and
description, but a question often asks about a detail only one section
names. OC 57's subject is "Changes in PSP & Customer communication to
prevent fraudulent transactions"; its section "Account Number Masking
Protocol" is what "How many digits of the account number may UPI apps
display?" needs, and the question went to the limits topic, where OC 57
is not listed.

The term index (`term_index.py`, saved as
`outputs/pageindex/term_index.json`) is like the index at the back of a
book. It holds the words of every circular's subject and description and
of each section's title and summary, stemmed lightly ("masking",
"masked" and "mask" meet). It is rebuilt from the tree files, in about
0.1 s, whenever one of them changes. For each question the LLM names two
to five terms a circular would use ("account number masking"). A section
matches a term when it holds every word of it. A term found in more than
12 circulars is too general to point anywhere and is skipped. Up to six
circulars found this way, of the question's product and not yet chosen,
are listed to the LLM in the topic guides' line format, with the section
titles that matched, and it picks from them as from one more guide part.
`--show-trace` marks those "term index: ...".

**Yearly documents are read in the year asked about.** NPCI reissues
some documents every financial year with nearly the same text: the RuPay
insurance program circulars and Annexures A to D (claims process, FAQs,
claim form, declaration form) for each card variant, and the
self-attestation circulars. The catalog links the years of one document
as a series (`link_series` in `catalog.py`, no LLM calls). Two documents
are one series when both name a year in their subject or file name, they
are of one product and different years, neither is an addendum, and
their title words mostly agree, naming the same annexure letter and card
variant. The current catalog has 60 documents in a series.

At retrieval, a chosen document of a series is replaced by the year the
question names ("in FY 2025-26"), or by the newest year when it names
none. Two chosen years of one document become one, which frees the
other's slot. The older years are still read when a question names their
year.

**Addenda are read with the circular they amend.** The catalog links
circulars by number (`link_addenda` in `catalog.py`, recomputed on every
save, no LLM calls):

-   A circular and its lettered addenda: OC 94 and OC 94A; OC 184, 184A
    and 184B. Addenda of a circular that is not indexed are linked to
    each other (OC 141B and OC 141D).
-   A circular whose subject names another's number: "Extension to UPI
    circular OC No. 60", "Compliance to Circular 15B and 32".

Two circulars with the same number and no letter are not linked (OC 97
is both an IMPS-and-UPI circular and a UPI one), nor is a lettered
circular whose subject neither says it amends something, names the
number, nor shares a distinctive word with the others (OC 39A of
2025-26, on deemed approval, is not an addendum of OC 39 of 2017-18).
RuPay numbers restart each financial year, so RuPay circulars are linked
only within one year. The current catalog has 72 linked pairs among 82
circulars.

At retrieval, each chosen circular brings up to two of its linked
circulars, newest first, placed right after it so their pages reach the
answer step early; links add at most two circulars beyond
`MAX_DOCS_TO_RETRIEVE`. `--show-trace` marks them "linked by number to
...".

**Circular numbers** in a question are matched as whole keys
(`circular_ids.py`): "OC 39", "OC-39", "OC039" and "Circular No. 39" are
all "39", and none of them matches OC 139 or a file whose download id is
"\_3919". An annexure or user manual attached to a circular (see zip
downloads under [How Indexing Works](#how-indexing-works)) carries its
circular's number, so "What does RuPay OC 39 say?" reads both.

## How Indexing Works

`batch_index.py` turns each circular PDF into a PageIndex tree: a table
of contents in which every section names its physical page range and
carries a short summary. It also places the circular in topics and
rewrites the `agents.md` guides. Querying later reads these guides and
outlines instead of searching chunks.

``` mermaid
flowchart TD
    A["circulars/manifest.csv<br/>+ downloaded PDFs and zips"] --> A2["zip downloads: each PDF inside<br/>unpacked as its own document"]
    A2 --> B{"Sync plan<br/>(batch_index.py)"}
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
        G --> H["Metadata from page 1:<br/>circular number, date, subject,<br/>product"]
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
        Q --> S["catalog entry: financial year;<br/>topics chosen from the agents.md guides<br/>(keyword lists when no LLM)"]
        S --> T[("catalog.json<br/>one entry per circular")]
        S --> U[("library/**/agents.md<br/>one routing guide per folder")]
    end
```

**0. Sync plan.** With no `--input-dir`, `batch_index.py` compares
`circulars/manifest.csv` with the catalog. Unchanged circulars are
skipped and withdrawn ones leave the catalog. A PDF whose page text
matches a tree built earlier under another filename reuses that tree.
Only new or revised circulars go through the steps below. `--dry-run`
prints the plan without changing the catalog.

Some circulars are published as a zip file holding the circular and its
annexures or user manual, sometimes in a folder or in a further zip
inside (RuPay OC 039, for example, holds the circular and an iRGCS user
manual). Each PDF inside is written to `outputs/pageindex/unpacked/` and
indexed as a document of its own, named
`<download name> - <PDF name>.pdf` so the circular number and financial
year in the download name stay visible. Names inside the zip are never
used as paths, sizes are capped, PDFs with identical content are kept
once, and a zip is unpacked again only when the download changes. A
withdrawn zip is not unpacked; the documents taken from it leave the
catalog.

**Attachments.** A PDF from a zip with no circular number of its own (an
annexure, a claim form, a user manual) is attached to the zip's
circular: the PDF whose number best matches the download name, with at
least three quarters of the number's words and digits found in it. Zip
667, "... NPCI - 2019-20 - RuPay - 003 - RuPay Insurance Program FY
2019-20 ...", holds NPCI/2019-20/RuPay/003 and also an older circular,
RuPay/2018-19/003; its four annexures are attached to the first, and the
older circular keeps its own number. When no number matches, or two
match equally, nothing is attached.

An attachment keeps its own pages and is never given the circular's
number. It takes the circular's date (and so its financial year) when it
has none, the two are linked as related circulars, and a question naming
the circular's number reads it too. In the topic guides and in citations
it is named with both, e.g.
`NFS_RuPay_iRGCS Automated Reset Password - User Manual V_1.0 (attached to NPCI/RuPay/OC-39/FY 25-26)`,
so page 6 of the 12-page manual is not read as page 6 of the 2-page
circular. The small model still tends to cite such a page with the
circular number alone; when the cited pages are not the circular's pages
in the context but belong to exactly one of its attachments, the
citation is rewritten with the attachment's label
(`relabel_attachment_citations` in `answerer.py`).

**1. Read the PDF** (`pdf_extractor.py`). PyMuPDF reads each page's text
layer and the PDF's bookmarks. A page with fewer than 30 characters of
text is treated as scanned and read with Tesseract at 300 dpi; the page
images are OCRed in Tesseract's own line order, which keeps the header
line with the circular number and date. Two OCR misreadings are
repaired: "%" before a number becomes "₹", and stray marks after a day
before a month ("07" August", "2™September") are removed. The circular
number, date, subject and the circulars it refers to are then read from
the first page with patterns for NPCI circular formats; the product (UPI
or RuPay) comes from the folder. The financial year
(`financial_year.py`) is read from the circular number ("NPCI/UPI/OC
No. 194/2023-24"), else from the issue date (April 2025 to March 2026 is
FY 2025-26), else from the manifest's year label or the file name. The
circular's own number and date come first because the website lists some
circulars under another year: of 310 indexed circulars with a date, 77
were listed under a different year than their number and date show (OC
193A, issued on 10 September 2024 as "OC 193A/2024-25", is listed under
FY 25-26).

**2. Build the section tree** (`tree_indexer.py`). One of four routes:

  -----------------------------------------------------------------------
  Route                   When                    What it does
  ----------------------- ----------------------- -----------------------
  Bookmarks               the PDF has 3 or more   Bookmarks become the
                          bookmarks               sections; the LLM
                                                  writes a summary for
                                                  each

  Single pass             1 or 2 pages            One LLM call returns
                                                  the sections, their
                                                  page ranges and
                                                  summaries, and cleaner
                                                  metadata and a
                                                  description of the
                                                  circular

  Multi-pass              3 or more pages         The first 2 pages are
                                                  read as in a single
                                                  pass. The LLM then
                                                  reads 2 pages at a
                                                  time, shown the
                                                  previous sections, and
                                                  continues the outline.
                                                  Anything it returns
                                                  outside those 2 pages
                                                  is discarded

  Heuristic               `--no-llm`, or an LLM   Sections start at
                          call fails              "Annexure" or numbered
                                                  headings; without them,
                                                  pages are grouped 5 at
                                                  a time. Summaries are
                                                  taken from the page
                                                  text
  -----------------------------------------------------------------------

**3. Repair the structure.** A small model often repeats a section in a
later batch, overlaps page ranges or skips pages. `clean_structure`
fixes this, so every page belongs to exactly one top-level section:

-   same-title sections that touch or overlap are merged ("Rules" and
    "Rules (continued)" become one section);
-   two sections with the same pages but different titles are combined,
    keeping both titles and summaries;
-   a section that lies inside the previous one becomes its child;
-   a section that starts inside the previous one is trimmed;
-   gaps are filled by extending the section before the gap.

Sections longer than `MAX_PAGES_PER_NODE` (5) then get page-range
children for any pages their own children do not cover, so tree search
can still point at a single page of a long annexure. Sections still
without a summary get the start of their page text.

A section split off by page count is titled only by its range, such as
"RuPay Insurance Program FAQs - Annexure B (pp. 8-12)", and its summary
is the first lines of its text, so tree search cannot tell that it holds
the benefit table. One more LLM call per such section reads its pages
and writes a title and summary naming what they contain: the tables and
what their rows list, limits, percentages, dates, codes and forms
(`retitle_page_ranges` in `tree_indexer.py`). For trees built before
this step, `python batch_index.py --retitle-sections` does the same; it
rewrites only the tree files. The 366 indexed circulars had 108 such
sections in 31 circulars.

**4. Finish and save** (`catalog.py`). Nodes are numbered (`0001`,
`0001.1`, ...) and the tree is written to `trees/<doc_id>_tree.json`
with the full text of every page. A newly built circular is then
**placed in topics by reading the library's guides** (see [The agents.md
library](#the-agentsmd-library)): one LLM call reads its product's
`agents.md` and chooses up to two topics. For a topic split into
subtopics, one more call reads the topic's guide and chooses up to two
subtopics. With `--no-llm`, or when a call gives no valid choice, the
keyword lists in `topics.py` decide.

`catalog.json` holds one entry per circular, newest financial year
first: its doc_id, file name, product, circular number, date, financial
year, subject, description, topics and subtopics (and which of them the
LLM placed), page count, the circulars linked to it by number and the
other years of a yearly document (see [Choosing circulars from a topic
guide](#choosing-circulars-from-a-topic-guide)) and, for a PDF from a
zip download, the circular it is attached to:

``` json
{"schema_version": 11,
 "circulars": [
   {"doc_id": "UPI_OC_226_...", "product": "upi", "circular_number": "NPCI/UPI/OC No. 226/2025-26",
    "financial_year": "FY 2025-26", "subject": "Introduction of Additional Authentication methods in UPI",
    "topics": ["Authentication & security", "Limits & transaction categories"], ...},
   ...]}
```

It is the one record of what is indexed: the guides, placement,
citations, named-circular lookup and sync all read it. The grouping by
product, topic and financial year is not stored there; it is the folder
layout of the library below. An index written by an earlier version
(`corpus_tree.json`, which grouped the same entries into a tree and
repeated a circular under each of its topics) is read the first time
`catalog.json` is missing and saved as `catalog.json`, with no LLM
calls. `corpus_tree.json` is left on disk and can be deleted afterwards.

### The agents.md library

Every time the catalog is saved, its circulars are written as folders
under `outputs/pageindex/library/`, each with an `agents.md` guide that
says where to go next:

    library/
    ├── agents.md                              # products: UPI, RuPay; rules for choosing one
    ├── upi/
    │   ├── agents.md                          # UPI's topics, numbered; rules for choosing one
    │   ├── mandate-recurring-payments/
    │   │   └── agents.md                      # its circulars by financial year, numbered; rules for choosing
    │   ├── reconciliation-disputes/           # a topic split into subtopics
    │   │   ├── agents.md                      # its subtopics, numbered
    │   │   ├── complaints-and-udir-upi-help/
    │   │   │   └── agents.md                  # the subtopic's circulars by financial year
    │   │   └── ...
    │   └── ...
    └── rupay/
        └── ...

A product or root guide lists its sub-folders as numbered headings, each
with its circular count, years, the keywords the topic covers, and its
three newest circulars. A topic guide lists its circulars under
financial-year headings. The guides are read in two places:

-   **Indexing**: a new circular is placed by its product guide (above).
-   **Questions**: see [Architecture](#architecture).

Each guide has a **Routing rules** section between
`<!-- routing-rules:start -->` and `<!-- routing-rules:end -->`.
Everything else is regenerated; the text between the markers is written
by hand and kept. Rules in the root guide decide the product, rules in a
product guide decide the topic, and rules in a topic guide are read when
choosing its circulars. For example, in `library/rupay/agents.md`:

``` markdown
<!-- routing-rules:start -->
- RuPay AutoPay, e-mandates on cards and pre-debit notifications go to RuPay security & fraud prevention.
<!-- routing-rules:end -->
```

A guide whose rules section is empty or reads "(none yet)" gets its
default rules from `library.py` the next time the guides are written:

-   **Root** (`DEFAULT_ROOT_RULES`): how to choose between UPI and
    RuPay, and that URCS is UPI while NFS, RGCS and iRGCS are RuPay.
-   **UPI and RuPay** (`DEFAULT_PRODUCT_RULES`): choose a "General"
    topic only when no other topic fits, plus rules for subjects the
    model sent to the wrong topic in the evaluation: collect-request
    restrictions, URCS access, maintenance alerts, RuPay AutoPay, NPCI
    incentives, and disputes on partner networks.
-   **Topic guides**: none.

Once a guide has rules of its own, they are kept and the defaults are
not applied again. After changing rules, run `--place-topics` (below) so
that circulars already indexed are placed under them too. A topic folder
whose circulars all move elsewhere keeps its guide on disk but is no
longer listed.

A circular with no placed topics (one indexed before the guides existed,
or indexed with no LLM) keeps its keyword topics from `topics.py`. All
366 circulars in the current index are placed. To place every circular
again by reading the guides (one LLM call each, about 0.5 s with
gemma4:e4b), run `python batch_index.py --place-topics`; it saves the
previous catalog as `catalog.json.bak` first.

Placing again only adds topics: a circular keeps the topics it has and
gains any new ones the model picks. A changed guide makes the model
reconsider every circular, and in the evaluation a full re-placement
dropped topics from circulars the change was not about, so questions
that had found them no longer did. Add `--fresh-topics` to replace each
circular's topics instead.

Each circular's line in a topic guide holds its number, date, subject
and description, up to 420 characters (`SUMMARY_CHARS` in `library.py`).
The description was written when its PageIndex tree was built, and the
fact a question names (an MCC code, a date, a limit) is often near its
end.

## Requirements

-   **Python 3.10 or later**
-   **Ollama** with the `gemma4:e4b` model (the default LLM), or an API
    key for Gemini or another OpenAI-compatible provider
-   **Tesseract OCR** with English language data, for scanned PDFs
-   **Google Chrome**, only for downloading circulars
    (`download_npci_circulars.py`)

## Quick Start

Commands are shown for Windows PowerShell, with the macOS/Linux
equivalent where it differs.

### 1. Create the virtual environment and install

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

On macOS/Linux, activate with `source .venv/bin/activate`.

To also download circulars or run tests, install the optional extras:

``` powershell
pip install -e ".[download,dev]"
```

### 2. Configure the LLM (`.env`)

``` powershell
Copy-Item .env.example .env
ollama pull gemma4:e4b
```

On macOS/Linux, use `cp .env.example .env`.

By default, indexing and queries use the local Gemma 4 E4B model through
Ollama: `LLM_BASE_URL=http://localhost:11434/v1`,
`LLM_MODEL_NAME=gemma4:e4b` and `LLM_API_KEY=ollama`. The key is a
placeholder; Ollama does not check it.

**Give the model an 8K context (recommended).** Ollama serves every
model with a 4096-token context unless told otherwise, although
gemma4:e4b supports 131072. At 4096 the answer step only sees about four
pages. Create a copy of the model with an 8192-token context; it shares
the original's weights, so it takes no extra disk space. Save a file
named `Modelfile` containing:

    FROM gemma4:e4b
    PARAMETER num_ctx 8192

Then create the model and point `.env` at it:

``` powershell
ollama create gemma4-e4b-8k -f Modelfile
```

    LLM_MODEL_NAME=gemma4-e4b-8k
    LLM_CONTEXT_TOKENS=8192

`LLM_CONTEXT_TOKENS` must match the context the model is served with:
the pipeline sizes every prompt to fit it. Alternatively, raise the
context length in Ollama's own settings (or set `OLLAMA_CONTEXT_LENGTH`
before starting Ollama) and set only `LLM_CONTEXT_TOKENS`.

**To use Gemini instead**, set:

    LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
    LLM_MODEL_NAME=gemini-2.5-flash
    LLM_API_KEY=<your Gemini API key>

Other OpenAI-compatible providers, such as OpenAI or a local vLLM
server, work the same way through `LLM_BASE_URL`, `LLM_MODEL_NAME` and
`LLM_API_KEY`.

**OCR:** on Windows, the project finds Tesseract automatically if it is
installed in `C:\Program Files\Tesseract-OCR` or
`C:\Program Files (x86)\Tesseract-OCR`. If it is installed elsewhere,
set `TESSDATA_PREFIX` to its `tessdata` folder.

### 3. Download circulars

``` powershell
python download_npci_circulars.py                           # fetch new and revised UPI + RuPay circulars
python download_npci_circulars.py --check --product rupay   # report what is new for RuPay; change nothing
```

The NPCI site refuses plain HTTP clients, so the downloader opens a
visible Chrome window and makes its requests from there. Keep the window
open until the script finishes.

Downloaded PDFs are stored under `circulars/<product>/<status>/`, where
status is `current`, `consolidated` or `withdrawn`. Every circular is
recorded in `circulars/manifest.csv` with its product and status; older
manifest rows without a product are treated as UPI. Each run that
downloads something also copies the new PDFs into
`updates/<date-time>/`.

### 4. Index circulars

``` powershell
python batch_index.py --dry-run     # show what would change
python batch_index.py --workers 4   # apply the changes
```

With no `--input-dir`, `batch_index.py` **syncs the catalog with
`circulars/manifest.csv`**: new and revised circulars are indexed, and
withdrawn ones are removed from the catalog (their tree files stay on
disk; `--include-withdrawn` keeps them searchable). Trees already built
under an older filename are reused when the page text matches, so
renamed files cost no LLM calls. Zip downloads are unpacked and each PDF
inside is indexed (see [How Indexing Works](#how-indexing-works)).
Before changing the catalog, it saves a copy as `catalog.json.bak`.

Other ways to run it:

``` powershell
# Index the 5 sample circulars in test_files/ (a quick first run)
python batch_index.py --input-dir test_files

# Build trees from document structure only, with no LLM calls (offline)
python batch_index.py --no-llm
```

  -----------------------------------------------------------------------
  Option                              Effect
  ----------------------------------- -----------------------------------
  `--input-dir DIR`                   Index every PDF in `DIR` instead of
                                      syncing with the manifest

  `--output-dir DIR`                  Write trees somewhere other than
                                      `outputs/pageindex`

  `--workers N`                       Index `N` circulars at a time
                                      (default 1)

  `--limit N`                         Process at most `N` PDFs

  `--force`                           Re-index PDFs that already have a
                                      tree

  `--no-llm`                          Build heuristic trees without
                                      calling the LLM

  `--dry-run`                         Sync mode: show the changes without
                                      making them

  `--include-withdrawn`               Sync mode: keep withdrawn circulars
                                      searchable

  `--records IDS`                     Sync mode: index only these
                                      manifest ids, e.g. `3785,666`
                                      (withdrawn circulars are still
                                      removed)

  `--place-topics`                    Place every indexed circular in
                                      topics by reading the `agents.md`
                                      guides, then exit; topics are
                                      added, never removed

  `--place-subtopics`                 Place every circular of a topic
                                      split into subtopics in subtopics
                                      by reading the topic's `agents.md`,
                                      then exit; subtopics are added,
                                      never removed

  `--fresh-topics`                    With `--place-topics` or
                                      `--place-subtopics`: replace each
                                      circular's topics or subtopics
                                      instead of adding to them

  `--retitle-sections`                Give each section titled only by
                                      its page range a title and summary
                                      from its pages (one LLM call each),
                                      then exit

  `--verbose`                         Print debug logs
  -----------------------------------------------------------------------

### 5. Ask questions

``` powershell
# One question, with every guide read and choice made
python query.py "What is the maximum UPI inward credit limit for P2PM merchants?" --show-trace

# Interactive chat
python query.py --show-trace

# Full result as JSON, for scripts
python query.py "What is UPI Vyapaar Saksham?" --json
```

### 6. Python API

``` python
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

  -----------------------------------------------------------------------
  Field                               Contents
  ----------------------------------- -----------------------------------
  `answer`                            The grounded answer text

  `citations`                         One entry per page placed in
                                      context: `doc_id`,
                                      `circular_number`, `date`,
                                      `filename`, `page_number`

  `retrieval`                         Selected circulars, selected tree
                                      nodes, page text and the reasoning
                                      trace

  `model_used`                        The model that wrote the answer

  `elapsed_seconds`                   Time taken
  -----------------------------------------------------------------------

## Configuration

All settings are read from `.env` or from environment variables.

  ------------------------------------------------------------------------------------
  Variable                       Default                       Purpose
  ------------------------------ ----------------------------- -----------------------
  `LLM_BASE_URL`                 `http://localhost:11434/v1`   OpenAI-compatible
                                                               endpoint

  `LLM_MODEL_NAME`               `gemma4:e4b`                  Model for indexing and
                                                               querying
                                                               (`gemma4-e4b-8k`
                                                               recommended, see Quick
                                                               Start step 2)

  `LLM_API_KEY`                  *(empty)*                     API key; any value
                                                               works for a localhost
                                                               endpoint

  `INDEX_MODEL_NAME`             `LLM_MODEL_NAME`              Separate model for
                                                               indexing

  `QUERY_MODEL_NAME`             `LLM_MODEL_NAME`              Separate model for
                                                               querying

  `LLM_TEMPERATURE`              `0.0`                         Sampling temperature

  `LLM_MAX_TOKENS`               `4096`                        Maximum tokens per LLM
                                                               response

  `LLM_TIMEOUT`                  `120`                         Seconds before an LLM
                                                               call times out

  `LLM_CONTEXT_TOKENS`           `4096`                        Context window of the
                                                               served model; prompts
                                                               are sized to fit it
                                                               (8192 recommended)

  `MAX_PAGES_PER_NODE`           `5`                           Largest page span for
                                                               one tree node

  `ADD_NODE_SUMMARY`             `true`                        Write a summary for
                                                               each tree node

  `ADD_DOC_DESCRIPTION`          `true`                        Write a summary for
                                                               each circular

  `MAX_DOCS_TO_RETRIEVE`         `4`                           Circulars read per
                                                               question

  `MAX_NODES_PER_DOC`            `5`                           Tree sections chosen
                                                               per circular

  `MAX_TOTAL_PAGES_IN_CONTEXT`   `20`                          Most pages passed to
                                                               the answer step (fewer
                                                               when they do not fit
                                                               the context)

  `INPUT_DIR`                    `circulars`                   Folder of circular PDFs

  `OUTPUT_DIR`                   `outputs/pageindex`           Folder for trees and
                                                               the catalog

  `TESSDATA_PREFIX`              *(detected on Windows)*       Tesseract language data
                                                               folder
  ------------------------------------------------------------------------------------

`OPENAI_API_KEY` and `OPENAI_API_BASE` are also accepted in place of
`LLM_API_KEY` and `LLM_BASE_URL`.

## Index Output

    outputs/pageindex/
    ├── catalog.json            # one entry per indexed circular: number, date, financial year, topics, ...
    ├── catalog.json.bak        # copy saved before the last sync or --place-topics changed the catalog
    ├── term_index.json         # words of section titles and summaries -> sections; rebuilt when a tree changes
    ├── unpacked/               # PDFs taken from zip downloads, one folder per zip
    ├── library/                # agents.md routing guides: product, then topic (and subtopic) folders
    └── trees/
        └── <doc_id>_tree.json  # one PageIndex tree per circular

Each tree file holds the circular's metadata (number, date, financial
year, subject, product, description, and the zip download it came from,
if any), its section tree, and the text of every page. This is the first
section node of the OC 242 tree:

``` json
{
  "node_id": "0001",
  "title": "Circular Header and Subject Introduction",
  "start_index": 1,
  "end_index": 1,
  "summary": "NPCI introduces the 'UPI Vyapaar Saksham Scheme' to boost UPI acceptance among small merchants, focusing on specific geographical areas. ...",
  "nodes": []
}
```

`start_index` and `end_index` are 1-based physical PDF page numbers,
which is what citations refer to.

## Project Layout

    batch_index.py               # index circulars / sync the catalog with the manifest
    query.py                     # command-line questions and chat
    eval.py                      # measure each pipeline stage against eval/questions.jsonl
    pipeline.py                  # Python API (create_pipeline)
    download_npci_circulars.py   # download new and revised circulars from NPCI
    pageindex_rag/
    ├── config.py                # .env loading and defaults
    ├── pdf_extractor.py         # page text extraction and OCR
    ├── tree_indexer.py          # PageIndex tree building
    ├── catalog.py               # catalog.json and the per-circular tree files
    ├── circular_ids.py          # circular numbers as exact keys ("OC-39" = "OC039" = "39")
    ├── topics.py                # UPI and RuPay topic and subtopic lists
    ├── library.py               # agents.md guides: writing, placing circulars, navigating
    ├── term_index.py            # term index of section titles and summaries
    ├── financial_year.py        # financial year of a circular and of a question
    ├── manifest_sync.py         # sync plan from circulars/manifest.csv
    ├── archives.py              # PDFs from zip downloads
    ├── retriever.py             # question -> guides -> circulars -> tree sections -> pages
    ├── answerer.py              # answer and citations
    ├── evaluation.py            # evaluation scoring
    ├── llm_client.py            # OpenAI-compatible client
    └── models.py                # data models
    eval/questions.jsonl         # evaluation questions with expected circulars and pages
    circulars/                   # downloaded PDFs and manifest.csv
    test_files/                  # 5 sample circulars
    tests/                       # pytest suite

## Running Tests

``` powershell
pip install -e ".[dev]"
python -m pytest
```

## Evaluation

`eval/questions.jsonl` holds questions whose answers are known, each
naming the circular(s) and page(s) that answer it and the facts a
correct answer must state. `eval.py` runs them through the pipeline and
scores each stage separately, so a wrong answer can be traced to the
stage that caused it:

  -----------------------------------------------------------------------
  Stage                               Counts as a hit when
  ----------------------------------- -----------------------------------
  Navigation                          the topics the guides led to hold
                                      an expected circular (or the
                                      question named it by number)

  Selection                           an expected circular is among those
                                      the LLM chose from the topic guides

  Tree search                         a chosen section covers an expected
                                      page

  Context                             an expected page was among the
                                      pages passed to the answer step

  Generated                           the LLM wrote an answer; a fallback
                                      dump of retrieved pages does not
                                      count

  Answer                              the LLM wrote an answer and every
                                      required fact appears in it

  Citation                            a citation names an expected
                                      circular and page

  Ranking (reported, not a hit)       MRR, Recall@5/10 and Precision@5 of
                                      the chosen circulars

  Citation quality (reported)         citation precision and
                                      expected-page coverage
  -----------------------------------------------------------------------

The ranking measures use the expected circulars of each question:

-   **MRR**: 1 ÷ the rank of the first expected circular, averaged over
    questions (0 when none is found).
-   **Recall@5 / @10**: the share of questions with an expected circular
    in the first 5 / 10.
-   **Precision@5**: the share of the first 5 (or of all, when fewer are
    chosen) that are expected circulars. Most questions expect one
    circular and up to 4 are chosen, so this stays below 1 even when
    retrieval is right.
-   **Citation precision**: the share of cited pages that are expected
    pages. Every page given to the model is cited (see Limitations), so
    this is low by design.
-   **Citation coverage**: the share of expected pages that are cited.

``` powershell
python eval.py --check-sources      # check every required fact is on its expected page (no LLM)
python eval.py --mode retrieval     # navigation and tree search, no answer
python eval.py                      # all stages, about 3-5 s per question on gemma4:e4b (RTX 5080)
python eval.py --ids upi-biometric-limit --mode full
python eval.py --tag year_specific
```

Each run writes `outputs/eval/<date-time>/results.jsonl` (one row per
question, including the answer) and `summary.json`. The console ends
with the hit rate per stage and, for each failed question, the earliest
stage that failed. That stage is where to look first.

**Adding questions.** Each line is one JSON object:

``` json
{"id": "rupay-autopay-afa-limit",
 "question": "What is the RuPay AutoPay limit per transaction for recurring transactions without additional factor of authentication after the 2022 enhancement?",
 "expected": [{"doc_id": "RuPay_I_OC015_I_FY_22_23_I_Circular_RuPay_AutoPay_AFA_Limit_enhancemen_2c0a3249", "pages": [1]}],
 "must_include": [["15000"]],
 "tags": ["limit"],
 "reviewed": false}
```

-   `expected` lists every circular that answers the question, such as
    both copies of a circular indexed twice. Any one of them counts.
-   `must_include` lists required facts. Each inner list holds
    acceptable wordings. Matching ignores case, commas in numbers,
    ordinal suffixes ("1st"), and "₹" vs "Rs", and matches whole words
    only, so `10000` does not match `210000`.
-   `doc_id` is the circular's id in `catalog.json`; page numbers are
    physical PDF pages.
-   Set `reviewed` to `true` once someone has checked the question
    against the PDF. The current questions were drafted from the indexed
    page text and are all unreviewed.
-   Tag a question `ocr_symbol` when the indexed text garbles the fact
    (for example, the rupee sign read as "2"). `--check-sources` then
    lists it as a known difference, not an error.

Run `python eval.py --check-sources` after re-indexing: a re-indexed
circular can get a new `doc_id` or different page text.

### Results

The 52 questions with gemma4:e4b at an 8192-token context, December
2026. All 366 circulars are placed in topics by the LLM. Columns, newest
first:

-   **Current**: default routing rules in the guides, placement that
    only adds topics, summary lines of up to 420 characters in the topic
    guides, and addenda read with the circular they amend.
-   **No links**: the same, without the addendum links.
-   **Rules only**: the rules, after placing every circular again from
    scratch, with 170-character summary lines.
-   **No rules**: the library as first built.
-   **BM25, two stages** and **BM25, single stage**: earlier designs
    with a BM25 shortlist over the page text, since removed.

  ---------------------------------------------------------------------------------
  Measure       Current     No links   Rules only No rules   BM25, two   BM25,
                                                             stages      single
                                                                         stage
  ------------- ----------- ---------- ---------- ---------- ----------- ----------
  Chosen topics 51/52       51/52      48/52      45/52      (no topics) (no
  hold a source                                                          topics)

  Chosen        50/52       50/52      42/52      38/52      50/52       47/52
  circulars                                                              
  include a                                                              
  source                                                                 

  Sections      46/52       46/52      38/52      35/52      46/52       42/52
  reached an                                                             
  expected page                                                          

  Expected page 46/52       45/52      38/52      34/52      47/52       43/52
  reached the                                                            
  answer step                                                            

  Correct       **50/52**   49/52      42/52      38/52      **51/52**   48/52
  answers                                                                

  Cites an      46/52       45/52      38/52      34/52      47/52       43/52
  expected                                                               
  circular and                                                           
  page                                                                   

  Chosen        0.846 /     0.846 /    0.707 /    0.625 /    0.905 /     0.894 /
  circulars MRR 0.962 /     0.962 /    0.808 /    0.731 /    0.962 /     0.904 /
  / Recall@5 /  0.549       0.570      0.530      0.497      0.510       0.809
  Precision@5                                                            

  Citation      0.388 /     0.397 /    0.393 /    0.338 /    0.415 /     0.663 /
  precision /   0.832       0.806      0.683      0.619      0.840       0.740
  coverage                                                               

  Seconds per   4.5 / 4.4 / 4.4 / 4.2  3.5        3.3        3.9 / 3.5 / 2.5 / 2.0
  question,     9.2         / 12.0                           20.2        / 7.2
  mean / median                                                          
  / max                                                                  
  ---------------------------------------------------------------------------------

A first version of the navigation, with keyword topics and the BM25
shortlist inside each topic, gave 40/52 correct answers.

**What each change did.**

-   **Rules.** The default rules were written for the 7 questions that
    were sent to the wrong topic, so the gain on those (0 to 6 correct)
    overstates how well they carry over to new questions. Placing every
    circular again under them also moved 101 of 366 circulars, not only
    the ones the rules are about, and 4 questions that were routed
    correctly before no longer were.
-   **Placement only adds topics.** `--place-topics` now keeps a
    circular's topics and adds new ones (`--fresh-topics` replaces
    them). Giving back the topics lost in that re-placement fixed 3 of
    those 4 questions.
-   **Longer summary lines.** The fact a question names is often at the
    end of a circular's description: OC-141B's line used to stop at
    "introducing specific controls for merchants..." and now ends
    "...not allowed from Android users starting November 10, 2022." This
    fixed the wrong-circular choices for the digital gold MCC,
    collect-request date, corporate disbursement cap, SDK data storage
    and URCS ISD questions. The cost is time: the RuPay insurance and
    UPI reconciliation guides no longer fit one prompt and are read in
    two parts.
-   **Addendum links.** For the secondary UPI ID question the topic
    guide chose OC 94A first and OC 94 fourth, and OC 94's page did not
    fit the answer step. The link now places OC 94 right after 94A, and
    the answer is correct. No other answer changed.

On the 45 questions the rules were not written for, correct answers went
from 38 (no rules) to 36 (rules only) to 42 (no links) to 43 (current).

**The 2 wrong answers:**

-   **Account-number masking.** The question went to "Limits &
    transaction categories" only; its circular (OC 57, "Changes in PSP &
    Customer communication to prevent fraudulent transactions") is under
    authentication, onboarding and branding. The subject does not
    mention masking.
-   **RGCS spec version for BIN files 91/92.** The right circular was
    chosen and tree search reached the expected page, but it did not fit
    the answer step: other chosen circulars' pages came first and used
    the context (see the page limit under Limitations).

### Choosing the context size

An earlier run of the 52 questions at three context sizes (same code and
index at the time, RTX 5080 16 GB) gave 50/52 correct answers at 4096,
and 51/52 at both 8192 and 16384, with the same speed (about 3.5 s
mean). The model used 394, 542 and 559 MB. 8192 is the recommended
setting: at 4096 only about three pages fit the answer step, and one
question that needs pages 8 and 20 of one circular was missed. Use 16384
if you raise `MAX_TOTAL_PAGES_IN_CONTEXT` or ask questions whose answers
span many pages.

## Hallucination Prevention and Evidence Verification

> **Status:** The controls in this section are proposed safeguards
> unless they are explicitly described as implemented elsewhere in this
> README. They should be added incrementally and evaluated against
> reviewed questions before being treated as production guarantees.

Retrieval alone does not guarantee a correct answer. The system can
still fail when it selects the wrong circular, misses the page
containing the answer, receives noisy OCR text, or generates a claim
that is not supported by the retrieved pages. The goal of these
safeguards is to make each answer traceable to source evidence and to
refuse unsupported claims.

### Evidence-first answer pipeline

Use a staged answer workflow:

``` mermaid
flowchart TD
    A[User question] --> B[Retrieve circulars and page ranges]
    B --> C{Evidence sufficient and relevant?}
    C -- No --> D[Try one targeted retrieval pass]
    D --> E{Evidence now sufficient?}
    E -- No --> F[Abstain or answer supported parts only]
    E -- Yes --> G[Extract exact evidence spans]
    C -- Yes --> G
    G --> H[Draft answer using evidence only]
    H --> I[Split answer into factual claims]
    I --> J[Verify each claim against its cited page]
    J --> K{All claims supported and citations valid?}
    K -- No --> L[Remove or revise unsupported claims]
    L --> J
    K -- Yes --> M[Return answer with page-level citations]
```

The answer generator should receive the retrieved page text and the
associated document metadata. It should not use its general knowledge to
fill missing circular-specific details.

### Evidence sufficiency and abstention

Before drafting, determine whether the retrieved pages actually answer
the question.

-   If the evidence fully supports the answer, answer directly.
-   If it supports only some parts of a multipart question, answer those
    parts and clearly identify what could not be verified.
-   If evidence is missing, irrelevant, unreadable, or contradictory, do
    not guess.
-   If a targeted second retrieval pass still cannot find evidence,
    return an explicit "not found in the retrieved circulars" response.
-   Distinguish "the circular does not state this" from "the system
    could not locate this information."

Suggested abstention response:

``` text
I could not verify this from the circular pages retrieved.
Please provide the circular number or financial year, or ask me to search
the relevant topic again.
```

Abstention should be calibrated with evaluation data: an overly strict
policy can refuse answerable questions, while an overly permissive
policy can produce unsupported answers.

### Claim-level grounding and citations

Instead of citing every page passed to the model, associate each factual
claim with the page(s) that support it.

For each claim, store or validate:

  -----------------------------------------------------------------------
  Field                               Purpose
  ----------------------------------- -----------------------------------
  `claim_text`                        One independently verifiable
                                      statement in the answer

  `doc_id`                            Exact document identifier from the
                                      catalog

  `circular_number`                   Circular identifier as shown in
                                      source metadata

  `page_number`                       Physical, 1-based PDF page number

  `evidence_text`                     Exact text excerpt supporting the
                                      claim

  `support_status`                    `supported`, `partially_supported`,
                                      `unsupported`, or `contradicted`
  -----------------------------------------------------------------------

Citation validation should be deterministic where possible:

1.  The cited `doc_id` must exist in `catalog.json`.
2.  The cited page must exist in that document's extracted page text.
3.  The page must have been included in the answer context or fetched
    during verification.
4.  The citation label must match the circular or attachment that owns
    the page.
5.  The evidence excerpt must be found in the source text, subject to a
    documented normalization policy for OCR and whitespace.
6.  A citation's existence is not enough: the evidence must support the
    claim.

A separate verifier can classify whether each claim is entailed by its
evidence, partially supported, contradicted, or unsupported. Treat the
verifier as a safeguard---not as ground truth---and test it against
human-reviewed examples. If a claim fails verification, remove it or
revise it using only the evidence; do not simply attach a citation to
it.

### Targeted retrieval retry

When a draft contains an unsupported claim or the evidence is
incomplete, perform at most one focused retry by default:

1.  Identify the missing fact or claim.
2.  Convert it into a specific retrieval sub-question.
3.  Use the term index, circular number, topic/subtopic guides, and
    PageIndex tree to find candidate pages.
4.  Fetch only the additional page(s) needed.
5.  Re-extract evidence and re-verify the claim.

Do not repeat broad retrieval indefinitely. Record the retry and its
outcome in the trace so that misses can be diagnosed.

### Conflicting, amended, and superseded circulars

The current number-based linking described earlier is useful, but it
does not establish a complete legal or regulatory precedence
relationship. Add an explicit relationship registry only when the
relationship is supported by the source circular or an authoritative
source.

Recommended relationship types:

-   `amends`
-   `supersedes`
-   `withdraws`
-   `extends`
-   `clarifies`
-   `replaces`
-   `references`

For each relationship, preserve the source of the relationship, the
relevant page, the effective date (if stated), and whether it has been
human-reviewed. Do not assume that the newest circular automatically
overrides an older one. If two retrieved circulars appear to conflict
and precedence cannot be established, surface the conflict and cite both
documents rather than silently choosing one.

### OCR and table safeguards

OCR output and table extraction are possible sources of factual errors,
especially for amounts, percentages, dates, BIN ranges, account-number
masks, and transaction limits.

Recommended safeguards:

-   Preserve extracted text alongside page images for source inspection.
-   Flag pages with low OCR confidence or unusually sparse extracted
    text.
-   For high-impact numeric facts, verify the value against the rendered
    PDF page when possible.
-   Keep table row/column structure when extracting limits, fees,
    thresholds, and eligibility conditions.
-   For tables split across pages, retain the table continuation
    context.
-   Do not normalize away meaningful symbols, decimal points, currency
    marks, or leading zeros.
-   Add evaluation cases specifically for OCR-symbol errors and
    table-based answers.

### Answer-generation prompt principles

The answer prompt should enforce these rules:

``` text
You are answering questions about NPCI UPI and RuPay circulars.

Use only the provided source-page evidence to state circular-specific facts.
Do not use prior knowledge to fill gaps.
Every factual claim must have a citation to the exact circular and physical PDF page
that supports it.
Do not invent circular numbers, dates, page numbers, amounts, percentages,
limits, conditions, or effective dates.
If evidence is missing or insufficient, say that it could not be verified.
If sources conflict and precedence is not established, explain the conflict
and cite both sources.
Answer only the parts of a multipart question that are supported.
Do not claim that a circular supersedes another unless the source evidence
establishes that relationship.
```

Prompt rules are not a substitute for programmatic citation validation
and claim checking.

### Evaluation additions

The existing evaluation measures retrieval and answer accuracy. Add
explicit groundedness and refusal checks using a reviewed dataset.

Recommended metrics:

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  Claim support rate                  Share of answer claims supported by
                                      cited evidence

  Unsupported claim rate              Share of claims with no adequate
                                      evidence

  Citation validity                   Share of citations pointing to an
                                      existing document and page

  Citation precision                  Share of cited pages that actually
                                      support the answer

  Citation coverage                   Share of required facts linked to
                                      supporting evidence

  Correct abstention rate             Share of unanswerable questions
                                      correctly refused

  False abstention rate               Share of answerable questions
                                      incorrectly refused

  Conflict handling accuracy          Whether conflicts are surfaced and
                                      precedence is handled correctly

  Numeric/table accuracy              Correctness of amounts, limits,
                                      percentages, dates, and
                                      table-derived facts
  -----------------------------------------------------------------------

Create reviewed evaluation groups for direct lookup, multipart
questions, multi-circular questions, year-specific questions,
unanswerable questions, contradictory circulars, amended circulars,
OCR-sensitive facts, table-based facts, and misleading-but-related
retrieval results. Keep development, validation, and held-out test
questions separate. Mark a question as reviewed only after its expected
answer and supporting page(s) have been checked against the PDF.

### Recommended implementation order

1.  **Evidence-first prompt + abstention:** reduce unsupported
    generation when retrieval is insufficient.
2.  **Citation validation:** reject citations to nonexistent documents
    or pages.
3.  **Claim-level evidence mapping:** ensure citations support each
    claim, not merely appear in the context.
4.  **Targeted retrieval retry:** recover facts missed during initial
    page selection.
5.  **Table/OCR validation:** focus on high-impact numeric and tabular
    details.
6.  **Amendment/supersession registry:** improve handling of regulatory
    changes with source-backed relationships.
7.  **Reviewed hallucination evaluation set:** measure whether each
    safeguard actually improves results.

These safeguards can reduce hallucinations and improve auditability, but
they cannot guarantee zero hallucinations. Reliability should be
reported using reviewed evaluation results, not by describing the system
as hallucination-free.

## Limitations

-   **A wrong turn early is only partly recoverable.** If the LLM picks
    the wrong topic, the right circular is seen only if the term index
    finds it, which needs a term the LLM names to appear in one of its
    section titles or summaries. Topic placement and routing rules in
    the guides are where to fix this (see [The agents.md
    library](#the-agentsmd-library)).
-   **Which rule replaced which is recorded only by number and by
    year.** An addendum is read together with the circular it amends
    when they are linked by number, and a yearly document is read in the
    year asked about (see [Choosing circulars from a topic
    guide](#choosing-circulars-from-a-topic-guide)). Nothing marks a
    rule as superseded otherwise. An addendum whose number and subject
    do not name the circular it changes is not linked, and a yearly
    document whose title names no year is not in a series.
-   **Subtopics are defined by hand** in `topics.py`, for the two topics
    whose guides were too long for one prompt. The next longest, about
    20,000 characters each (RuPay card products, UPI limits, UPI
    merchant acceptance), will need the same once they outgrow one
    prompt; add them to `SUBTOPIC_KEYWORDS` and run `--place-subtopics`.
-   **Citations list every page given to the model**, not only the pages
    the answer relied on.
-   **Tables are read as plain page text.** Limits and fees inside
    tables, especially tables split across pages, can be misread.
-   **OCR quality varies** on scanned circulars, and low-quality pages
    are not flagged. Tesseract's English data has no "₹": a "₹" read as
    "%" before a number is repaired, but one read as "2" or "Z" is not
    (for example "₹10,000" can appear as "210,000"). Adding Tesseract's
    Hindi data (`hin`) may help; this has not been tested.
-   **The answer step sees a limited number of pages**: about 4 at
    Ollama's default 4096-token context, about 5 on average at the
    recommended 8192 (more when pages are short), and at most
    `MAX_TOTAL_PAGES_IN_CONTEXT` (20). Pages are taken in turn from each
    selected circular, so an answer spread over many pages of one long
    circular can still miss a page. See [Choosing the context
    size](#choosing-the-context-size).
-   **A small local model can pick the wrong circular** when a question
    is vague. `--show-trace` shows each guide read and what was chosen;
    a larger `QUERY_MODEL_NAME` helps.
