# Document AI Pipeline

A RAG pipeline that ingests unstructured documents (PDFs, invoices, insurance forms, receipts, charts, slides), extracts structured data with confidence scores, and enables natural-language queries with source attribution.

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your API keys to .env
uvicorn api.main:app --reload
```

See [PLAN.md](PLAN.md) for architecture and implementation details.
See [MODEL_GUIDE.md](MODEL_GUIDE.md) for document AI model options.
