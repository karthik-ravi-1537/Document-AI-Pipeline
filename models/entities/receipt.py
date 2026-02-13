"""Receipt extraction schema."""

from .base import BaseExtractionResult, ExtractedField, LineItem


class Receipt(BaseExtractionResult):
    merchant_name: ExtractedField
    date: ExtractedField
    line_items: list[LineItem]
    subtotal: ExtractedField
    tax: ExtractedField
    total: ExtractedField
    payment_method: ExtractedField | None = None
