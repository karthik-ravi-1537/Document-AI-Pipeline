from .base import BaseExtractionResult, ExtractedField, LineItem
from .insurance import InsurancePolicy
from .invoice import Invoice
from .receipt import Receipt

SCHEMA_REGISTRY: dict[str, type[BaseExtractionResult]] = {
    "invoice": Invoice,
    "insurance": InsurancePolicy,
    "receipt": Receipt,
}

__all__ = [
    "ExtractedField",
    "LineItem",
    "BaseExtractionResult",
    "Invoice",
    "InsurancePolicy",
    "Receipt",
    "SCHEMA_REGISTRY",
]
