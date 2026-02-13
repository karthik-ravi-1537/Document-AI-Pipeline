"""API response models."""

from typing import Any

from pydantic import BaseModel

from .base import SourceInfo


class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    chunks_created: int
    source_files: list[str]


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    model_used: str


class ExtractResponse(BaseModel):
    data: dict[str, Any]
    schema_name: str
    model_used: str
    overall_confidence: float
