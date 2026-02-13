"""Base request model with shared fields."""

from pydantic import BaseModel, Field


class BaseRequest(BaseModel):
    top_k: int = Field(default=5, ge=1, le=20)
