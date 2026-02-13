"""API request models."""

from pydantic import Field

from .base import BaseRequest


class QueryRequest(BaseRequest):
    question: str


class ExtractRequest(BaseRequest):
    question: str
    schema_name: str = Field(description="One of: invoice, insurance, receipt")
