"""Prompts and reply sizes for building a circular's page tree."""



TREE_GENERATION_SYSTEM_PROMPT = """You are a PageIndex document structuring expert for financial and regulatory circulars such as NPCI UPI and RuPay circulars.
Your job is to convert a document's pages into a hierarchical PageIndex tree (JSON) so an LLM can navigate it without vector embeddings.

Rules:
1. Every page is wrapped in <physical_index_N> ... </physical_index_N> where N is the 1-based physical page number.
2. Identify logical sections, subsections, and annexures (e.g., Header & Subject, Background / Purpose, Key Directives / Limits / Rules, Compliance & Timelines, Annexure A/B, etc.).
3. Each node MUST have:
   - "title": clear, descriptive section title
   - "start_index": integer 1-based start page
   - "end_index": integer 1-based end page (>= start_index)
   - "summary": concise 1-3 sentence summary capturing key rules, limits, entities, dates, or tables in this section
   - "nodes": list of child nodes (can be empty [])
4. Cover all pages from 1 to {page_count} without gaps.
5. Also extract/refine circular metadata:
   - "circular_number": official circular number (e.g. "NPCI/UPI/OC No. 192/2023-24")
   - "date": issue date
   - "subject": official subject line
   - "doc_description": 2-3 sentence overall summary of what this circular mandates and who it applies to.

Return ONLY valid JSON with this exact schema:
{{
  "circular_number": "...",
  "date": "...",
  "subject": "...",
  "doc_description": "...",
  "structure": [
    {{
      "title": "...",
      "start_index": 1,
      "end_index": 1,
      "summary": "...",
      "nodes": []
    }}
  ]
}}"""
TREE_CONTINUE_SYSTEM_PROMPT = """You are continuing a PageIndex hierarchical tree for a long circular/manual.
You are given the sections found so far and the next batch of pages wrapped in <physical_index_N> ... </physical_index_N>.

Rules:
1. Describe ONLY the pages in this batch. Every start_index and end_index must lie within the batch's page range.
2. Do NOT repeat sections that were found earlier.
3. If the first page(s) of this batch continue the last section found so far, return a node for those pages with EXACTLY the same title as that section.
4. Cover every page of the batch.

Return ONLY valid JSON:
{{
  "structure": [
    {{
      "title": "...",
      "start_index": <int>,
      "end_index": <int>,
      "summary": "...",
      "nodes": []
    }}
  ]
}}"""
NODE_SUMMARY_PROMPT = """Write a complete, concise summary of this NPCI UPI or RuPay circular section in full sentences.
Include each actionable rule, limit, amount or percentage, code (including MCC), date or deadline,
applicability condition, exception, and key defined term present in the section. Preserve exact values
and negations. Describe relevant table labels with their values. Use only the supplied text; do not infer
or omit a fact because it appears elsewhere. Use as many sentences as needed, and end with complete
sentence punctuation. Never use an ellipsis or stop mid-sentence.

Section Title: {title}
Content (Pages {start_index}-{end_index}):
{text}

Return ONLY the summary text (no preamble)."""
SECTION_TITLE_PROMPT = """Below are pages {start_index}-{end_index} of an NPCI UPI or RuPay document ("{document}"), from its part titled "{parent}".
These pages were split off by page count, so their title says nothing about what is on them.
Write a title and a summary that name what these pages contain: the specific rules, the tables and
what their rows list, limits, percentages, amounts, dates, codes, questions answered and forms,
so a reader can tell from the title and summary alone whether an answer is on these pages.

Return ONLY valid JSON:
{{"title": "<at most 12 words>", "summary": "<2-3 sentences>"}}"""
TREE_INDEX_REPLY_TOKENS = 800
SECTION_RETITLE_REPLY_TOKENS = 300
NODE_SUMMARY_REPLY_TOKENS = 500
NODE_SUMMARY_RETRY_TOKENS = 4000
NODE_SUMMARY_CHUNK_CHARS = 6000
DOC_DESC_REPLY_TOKENS = 300
