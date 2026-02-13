"""Invoice extraction schema."""

from .base import BaseExtractionResult, ExtractedField, LineItem


class Invoice(BaseExtractionResult):
    vendor_name: ExtractedField
    invoice_number: ExtractedField
    date: ExtractedField
    due_date: ExtractedField
    line_items: list[LineItem]
    subtotal: ExtractedField
    tax: ExtractedField
    total: ExtractedField
    purchase_order: ExtractedField | None = None
