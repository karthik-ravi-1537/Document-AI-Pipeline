"""POST /ingest — upload and process documents."""

import os
import shutil
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from config.constants import IMAGE_EXTENSIONS
from ingestion.chart_parser import ChartParser
from ingestion.chunker import RecursiveChunker
from ingestion.document_loader import DocumentLoader
from ingestion.embedder import Embedder
from models.dto.base import DocumentMetadata
from models.dto.document import Document
from models.response.api import IngestResponse
from storage.vector.store import VectorStore

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(files: list[UploadFile] = File(...)):
    """Upload one or more documents. They are parsed, chunked, embedded, and stored."""
    loader = DocumentLoader()
    chunker = RecursiveChunker()
    embedder = Embedder()
    store = VectorStore()
    chart_parser = ChartParser()

    all_chunks = []
    source_files = []

    for upload_file in files:
        suffix = os.path.splitext(upload_file.filename or "")[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(upload_file.file, tmp)
            tmp_path = tmp.name

        try:
            documents = loader.load(tmp_path)

            # For images, also get a vision-model chart description
            ext = suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                try:
                    chart_text = chart_parser.parse(tmp_path)
                    documents.append(
                        Document(
                            text=f"[Chart/Image Description]\n{chart_text}",
                            metadata=DocumentMetadata(
                                source_file=upload_file.filename or "unknown",
                                file_type="chart_description",
                                page_number=1,
                                total_pages=1,
                            ),
                        )
                    )
                except Exception:
                    pass  # Chart parsing failed; OCR text still available

            # Override source_file with original filename
            for doc in documents:
                doc.metadata.source_file = upload_file.filename or "unknown"

            chunks = chunker.chunk_documents(documents)
            all_chunks.extend(chunks)
            source_files.append(upload_file.filename or "unknown")
        finally:
            os.unlink(tmp_path)

    if not all_chunks:
        raise HTTPException(
            status_code=400,
            detail="No content extracted from uploaded files.",
        )

    # Embed all chunks
    texts = [c.text for c in all_chunks]
    embeddings = embedder.embed_texts(texts)

    # Store in vector DB
    chunk_ids = [c.chunk_id for c in all_chunks]
    metadatas = [
        {
            "source_file": c.metadata.source_file,
            "file_type": c.metadata.file_type,
            "page_number": c.metadata.page_number or 0,
            "chunk_index": c.chunk_index,
        }
        for c in all_chunks
    ]
    store.add_chunks(chunk_ids, embeddings, texts, metadatas)

    return IngestResponse(
        status="success",
        documents_processed=len(source_files),
        chunks_created=len(all_chunks),
        source_files=source_files,
    )
