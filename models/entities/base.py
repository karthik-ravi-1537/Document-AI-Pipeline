"""Base extraction schema with per-field confidence scoring."""

from typing import Any

from pydantic import BaseModel, Field


class ExtractedField(BaseModel):
    """A single extracted value with confidence metadata."""

    value: Any
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence 0-1")
    source_page: int | None = None
    source_snippet: str | None = None


class LineItem(BaseModel):
    """A line item within an invoice or receipt."""

    description: ExtractedField
    quantity: ExtractedField
    unit_price: ExtractedField
    amount: ExtractedField


class BaseExtractionResult(BaseModel):
    """Base class for all extraction results."""

    source_document: str
    extraction_model: str
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    def compute_overall_confidence(self) -> float:
        """Average confidence across all ExtractedField members."""
        fields = [
            v for v in self.__dict__.values() if isinstance(v, ExtractedField)
        ]
        if not fields:
            return 0.0
        return sum(f.confidence for f in fields) / len(fields)
