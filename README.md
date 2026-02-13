# Document AI Pipeline

A RAG pipeline that ingests unstructured documents (PDFs, invoices, insurance forms, receipts, charts, slides), extracts structured data with per-field confidence scores, and enables natural-language queries with source attribution.

## Quick Start

```bash
uv sync
cp .env.example .env
# Add your API keys to .env
uv run main.py
```

Server starts at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## What It Does

Upload a collection of documents. The system parses them, chunks the content, generates embeddings, and stores them in a vector database. From there you can:

- **Ask questions** and receive answers grounded in your documents, with source citations
- **Extract structured fields** (vendor name, total, policy number, dates) into typed JSON with per-field confidence scores
- **Switch LLM providers** between OpenAI and Anthropic via a single env var

## Architecture

```
Documents (PDF, PPTX, images, text)
    |
    v
[DocumentLoader] ── format detection, PyMuPDF / python-pptx / PaddleOCR
    |
    v
[ChartParser] ── vision model describes charts/figures as text (optional)
    |
    v
[RecursiveChunker] ── splits text with configurable size (1000) & overlap (200)
    |
    v
[Embedder] ── OpenAI text-embedding-3-small, batched
    |
    v
[ChromaDB] ── persistent vector store, cosine similarity
    |
    v
[QueryEngine] ── embed query → retrieve top-k → assemble context → LLM → answer
    |
    v
[StructuredExtractor] ── retrieve → LLM + Pydantic schema → typed JSON + confidence
```

## API

| Method | Path       | Description                                          |
|--------|------------|------------------------------------------------------|
| `POST` | `/ingest`  | Upload documents (multipart). Parses, chunks, embeds, stores |
| `POST` | `/query`   | RAG query — returns answer with source citations     |
| `POST` | `/extract` | Structured extraction — returns typed JSON with per-field confidence |
| `GET`  | `/health`  | Health check                                         |
| `GET`  | `/stats`   | Vector store stats (total chunks, collection name)   |
| `GET`  | `/docs`    | Swagger UI                                           |

### Ingest Documents

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@invoice.pdf" \
  -F "files=@receipt.png"
```

```json
{
  "status": "success",
  "documents_processed": 2,
  "chunks_created": 14,
  "source_files": ["invoice.pdf", "receipt.png"]
}
```

### Query Documents

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the total on the Acme invoice?", "top_k": 5}'
```

```json
{
  "answer": "The total on the Acme Corp invoice is $12,450.00 ...",
  "sources": [
    {"source_file": "invoice.pdf", "page_number": 1, "snippet": "...", "distance": 0.15}
  ],
  "model_used": "gpt-4o"
}
```

### Extract Structured Data

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"question": "Extract invoice details", "schema_name": "invoice", "top_k": 5}'
```

```json
{
  "data": {
    "vendor_name": {"value": "Acme Corp", "confidence": 0.95, "source_page": 1, "source_snippet": "Acme Corp\n123 Main St"},
    "total": {"value": "$12,450.00", "confidence": 0.98, "source_page": 1, "source_snippet": "Total Due: $12,450.00"},
    "line_items": [...],
    "overall_confidence": 0.92
  },
  "schema_name": "invoice",
  "model_used": "gpt-4o",
  "overall_confidence": 0.92
}
```

Available schemas: `invoice`, `insurance`, `receipt`.

## Document Types & Parser Rationale

### PDF (digital, text-embedded)

**Parser:** PyMuPDF (`fitz`)

Text is already embedded in the PDF — no OCR needed. PyMuPDF extracts text directly from the PDF structure, which is faster and more accurate than any OCR or vision model. It also exposes image metadata per page (used to flag pages that may need chart parsing).

**Why not pdfplumber?** PyMuPDF is significantly faster and handles a wider range of PDF encodings. pdfplumber is better for table extraction specifically, but we handle tables downstream via LLM extraction rather than rule-based parsing.

**Why not LlamaParse?** LlamaParse is a cloud service (API call per document). PyMuPDF runs locally with zero latency and no API costs. For digital PDFs, there's no accuracy advantage to sending them through an external service.

### PDF (scanned / image-based)

**Parser:** PaddleOCR

Scanned PDFs contain page images, not embedded text. PyMuPDF will return empty strings for these pages, but it detects that images exist (`has_images` metadata flag). PaddleOCR handles the OCR step — it supports 100+ languages, runs on CPU, and has strong accuracy on noisy/skewed documents.

**Why not Tesseract?** Tesseract gives you text but not structure. It has no layout awareness — "Total: $5,000" in an invoice table is indistinguishable from "Total" in a header. PaddleOCR's PP-StructureV3 preserves spatial relationships between text elements. Tesseract also struggles with noisy images, skewed pages, and non-standard fonts where PaddleOCR is more robust.

**Why not Surya?** Surya is excellent for layout-aware OCR and would be a strong alternative. PaddleOCR was chosen because it's more mature, has broader language support, and runs well on CPU without GPU requirements. Surya could be swapped in with minimal code changes.

### PPTX (PowerPoint)

**Parser:** python-pptx

Native Python library that reads the PPTX XML format directly. Extracts slide text from text frames, table content (joined with `|` separators), and speaker notes. No OCR or model needed — the text is in the file structure.

**Why not convert to PDF first?** Converting PPTX to PDF loses speaker notes and table structure. Direct parsing preserves everything. Embedded images within slides are not extracted in the MVP (they'd need to be exported and run through the chart parser).

### Images (PNG, JPG, TIFF, BMP) — receipts, photos, scans

**Parser:** PaddleOCR (text extraction) + Vision LLM (chart/figure understanding)

Images get two-pass processing:

1. **PaddleOCR** extracts any readable text (receipts, photographed documents, handwriting attempts). This gives the vector store searchable text content.
2. **Vision LLM** (GPT-4o or Claude, based on `LLM_PROVIDER`) describes charts, graphs, and figures as structured text — axis labels, data points, trends. This description is stored as a separate chunk so the RAG engine can answer questions about visual content.

**Why not DePlot/Pix2Struct for charts?** DePlot converts charts to data tables, which is great for structured chart data. But it requires an additional model dependency and only handles charts — not photographs, infographics, or mixed visual content. A general vision LLM handles all image types with a single call. DePlot is a good optimization for Phase 2 if chart accuracy needs to improve.

**Why not DocTR for OCR?** DocTR is strong on forms and receipts but less battle-tested than PaddleOCR across diverse document types. PaddleOCR's PP-OCRv5 has broader multilingual support and handles noisy/skewed images better. Either would work here.

### Text, Markdown, CSV

**Parser:** Direct file read (`Path.read_text()`)

No parsing library needed. The raw text is read and chunked directly. CSV files are treated as text (not parsed into rows/columns) — the LLM handles tabular interpretation during extraction.

### Summary

| Document Type | Parser | Why This Parser |
|---------------|--------|-----------------|
| PDF (digital) | PyMuPDF | Fastest, most reliable. Text is already embedded — no model needed |
| PDF (scanned) | PaddleOCR | Layout-aware OCR, handles noise/skew, runs on CPU, 100+ languages |
| PPTX | python-pptx | Native format parsing. Preserves tables and speaker notes |
| Images (text) | PaddleOCR | Robust OCR for receipts, photos, scanned documents |
| Images (charts) | GPT-4o / Claude vision | General-purpose visual understanding, no task-specific model needed |
| Text/MD/CSV | Direct read | No parsing needed |

### Future Upgrades (post-MVP)

- **LayoutLMv3** for invoices/forms — spatial layout features for precise field extraction from structured documents
- **Nougat** for research papers — preserves math (LaTeX), tables, and academic structure
- **Surya** as alternative OCR — stronger layout detection, good for multi-column documents
- **DePlot** for charts — converts chart images to structured data tables for higher accuracy

## Extraction Schemas

Each extraction returns per-field confidence scores (0.0–1.0) and the source snippet that informed each value.

**Invoice** — vendor name, invoice number, date, due date, line items, subtotal, tax, total, purchase order

**Insurance Policy** — policy number, holder, coverage type, effective/expiration dates, premium, deductible, coverage limit, provider

**Receipt** — merchant, date, line items, subtotal, tax, total, payment method

## Configuration

All settings via `.env` (see `.env.example`):

```bash
# LLM provider: "openai" or "anthropic"
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...     # only needed if LLM_PROVIDER=anthropic

# Models
OPENAI_MODEL=gpt-4o
ANTHROPIC_MODEL=claude-sonnet-4-20250514
EMBEDDING_MODEL=text-embedding-3-small  # always OpenAI

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5

# Vector store
CHROMA_PERSIST_DIR=./chroma_data
```

Note: `OPENAI_API_KEY` is always required (embeddings use OpenAI). `ANTHROPIC_API_KEY` is only needed when `LLM_PROVIDER=anthropic`.

## Project Structure

```
Document-AI-Pipeline/
├── main.py                      # FastAPI entry point (uv run main.py)
├── config/
│   ├── settings.py              # Pydantic BaseSettings from .env
│   └── constants.py             # Project-wide constants (extensions, LLM params, etc.)
├── models/
│   ├── entities/                # Domain schemas (Invoice, Insurance, Receipt)
│   │   ├── base.py              # ExtractedField, LineItem, BaseExtractionResult
│   │   ├── invoice.py
│   │   ├── insurance.py
│   │   └── receipt.py
│   ├── dto/                     # Internal data objects
│   │   ├── base.py              # DocumentMetadata
│   │   ├── document.py          # Document, Chunk
│   │   └── query.py             # QueryResult
│   ├── request/                 # API request models
│   │   ├── base.py              # BaseRequest
│   │   └── api.py               # QueryRequest, ExtractRequest
│   └── response/                # API response models
│       ├── base.py              # ErrorResponse, SourceInfo
│       └── api.py               # IngestResponse, QueryResponse, ExtractResponse
├── ingestion/
│   ├── document_loader.py       # Multi-format loading
│   ├── chart_parser.py          # Vision model chart understanding
│   ├── chunker.py               # Recursive text splitting
│   └── embedder.py              # OpenAI embeddings
├── storage/
│   └── vector/                  # ChromaDB vector store
│       ├── config.py            # Client initialization
│       └── store.py             # Insert, query, delete operations
├── extraction/
│   ├── query_engine.py          # RAG pipeline
│   ├── structured_output.py     # LLM extraction + Pydantic validation
│   └── prompts.py               # Prompt templates
├── api/
│   └── routes/
│       ├── ingest.py            # POST /ingest
│       ├── query.py             # POST /query
│       └── extract.py           # POST /extract
├── evaluation/                  # (post-MVP) RAGAS metrics, LLM-as-Judge
├── app/                         # (post-MVP) Streamlit UI
├── data/sample_docs/            # Sample documents for testing
├── pyproject.toml
└── .env.example
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Document parsing | PyMuPDF, python-pptx, PaddleOCR |
| Chart understanding | GPT-4o / Claude vision |
| Chunking | Custom recursive splitter |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB (persistent, cosine similarity) |
| LLM | GPT-4o or Claude (configurable) |
| Structured output | Pydantic models + LLM extraction |
| API | FastAPI |
