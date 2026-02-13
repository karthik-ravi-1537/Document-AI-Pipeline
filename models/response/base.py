"""Base response models and shared response types."""

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    detail: str


class SourceInfo(BaseModel):
    source_file: str | None
    page_number: int | None
    snippet: str
    distance: float
