"""Prompt templates for RAG queries, structured extraction, and chart parsing."""

RAG_SYSTEM_PROMPT = """\
You are a helpful document analysis assistant. Answer questions based \
on the provided context from documents.

Rules:
- Only use information from the provided context
- If the context doesn't contain enough information, say so
- Cite the source document and page number when possible
- Be precise with numbers, dates, and proper nouns"""

RAG_USER_PROMPT = """\
Context from retrieved documents:
---
{context}
---

Question: {question}

Provide a detailed answer based on the context above. Include source citations."""

EXTRACTION_SYSTEM_PROMPT = """\
You are a structured data extraction specialist. Extract information \
from document text into the exact JSON schema provided.

Rules:
- Extract only information explicitly present in the text
- For each field, provide a confidence score from 0.0 to 1.0
- Set confidence to 0.0 and value to null if the field is not found
- Include the source_snippet (the exact text passage) that informed each extraction
- Include the source_page number if it can be determined from context
- Be precise: dollar amounts must include cents, dates must be complete"""

EXTRACTION_USER_PROMPT = """\
Document context:
---
{context}
---

Extract data into this JSON schema:
{schema_description}

Return ONLY valid JSON matching the schema. Every field must include:
- "value": the extracted value (or null if not found)
- "confidence": float 0.0-1.0 indicating certainty
- "source_page": page number if known (or null)
- "source_snippet": exact text passage used (or null)

JSON output:"""

CHART_PROMPT = """\
Describe this chart/figure in detail. Include:
- Chart type (bar, line, pie, table, etc.)
- Axis labels and ranges
- All data points or values you can read
- Key trends or takeaways
Format the description as structured text that preserves the data."""
