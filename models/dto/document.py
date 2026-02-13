"""Document and Chunk DTOs flowing through the ingestion pipeline."""

from dataclasses import dataclass

from .base import DocumentMetadata


@dataclass
class Document:
    """A single logical page / slide / image extracted from a file."""

    text: str
    metadata: DocumentMetadata


@dataclass
class Chunk:
    """A text chunk with inherited document metadata."""

    text: str
    chunk_index: int
    metadata: DocumentMetadata
    chunk_id: str  # deterministic: "{source_file}::p{page}::c{idx}"
