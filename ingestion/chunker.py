"""Text chunking with configurable size and overlap."""

from config import get_settings
from config.constants import SEPARATORS
from models.dto.base import DocumentMetadata
from models.dto.document import Chunk, Document


class RecursiveChunker:
    """Split text into overlapping chunks using recursive character splitting."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk a list of Documents. Returns flat list of Chunks."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            texts = self._split_text(doc.text)
            for idx, chunk_text in enumerate(texts):
                chunk_id = (
                    f"{doc.metadata.source_file}"
                    f"::{doc.metadata.file_type}"
                    f"::p{doc.metadata.page_number}"
                    f"::c{idx}"
                )
                all_chunks.append(
                    Chunk(
                        text=chunk_text,
                        chunk_index=idx,
                        metadata=DocumentMetadata(
                            source_file=doc.metadata.source_file,
                            file_type=doc.metadata.file_type,
                            page_number=doc.metadata.page_number,
                            total_pages=doc.metadata.total_pages,
                        ),
                        chunk_id=chunk_id,
                    )
                )
        return all_chunks

    def _split_text(self, text: str) -> list[str]:
        """Entry point for recursive splitting."""
        if not text or not text.strip():
            return []
        return self._recursive_split(text, SEPARATORS)

    def _recursive_split(
        self, text: str, separators: list[str]
    ) -> list[str]:
        """Try splitting on each separator in order. Merge small pieces."""
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        separator = separators[0]
        remaining = separators[1:] if len(separators) > 1 else separators

        # Last-resort character-level split
        if not separator:
            step = self.chunk_size - self.chunk_overlap
            return [
                text[i : i + self.chunk_size].strip()
                for i in range(0, len(text), step)
                if text[i : i + self.chunk_size].strip()
            ]

        pieces = text.split(separator)
        chunks: list[str] = []
        current = ""

        for piece in pieces:
            candidate = (
                f"{current}{separator}{piece}".strip()
                if current
                else piece.strip()
            )
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(piece) > self.chunk_size:
                    chunks.extend(self._recursive_split(piece, remaining))
                    current = ""
                else:
                    current = piece.strip()

        if current:
            chunks.append(current)

        # Apply overlap
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                tail = chunks[i - 1][-self.chunk_overlap :]
                overlapped.append(f"{tail} {chunks[i]}")
            chunks = overlapped

        return chunks
