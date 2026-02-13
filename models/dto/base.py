"""Base DTO — shared metadata for documents and chunks."""

from dataclasses import dataclass, field


@dataclass
class DocumentMetadata:
    """Metadata attached to every document and chunk in the pipeline."""

    source_file: str
    file_type: str  # "pdf", "pptx", "image", "txt"
    page_number: int | None = None
    total_pages: int | None = None
    extra: dict = field(default_factory=dict)
