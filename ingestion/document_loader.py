"""Multi-format document loader — PDF, PPTX, images (OCR), plain text."""

from pathlib import Path

from config.constants import SUPPORTED_EXTENSIONS
from models.dto.base import DocumentMetadata
from models.dto.document import Document


class DocumentLoader:
    """Load documents from various formats into a list of Document objects.

    Each Document represents one logical page / slide / image.
    """

    def load(self, file_path: str | Path) -> list[Document]:
        """Load a single file. Returns one Document per page/slide/image."""
        path = Path(file_path)
        ext = path.suffix.lower()
        file_type = SUPPORTED_EXTENSIONS.get(ext)
        if file_type is None:
            raise ValueError(f"Unsupported file type: {ext}")

        loader = getattr(self, f"_load_{file_type}")
        return loader(path)

    def load_directory(self, dir_path: str | Path) -> list[Document]:
        """Load all supported files from a directory (non-recursive)."""
        dir_path = Path(dir_path)
        documents: list[Document] = []
        for path in sorted(dir_path.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                documents.extend(self.load(path))
        return documents

    def _load_pdf(self, path: Path) -> list[Document]:
        """Extract text per page using PyMuPDF."""
        import fitz

        doc = fitz.open(str(path))
        documents: list[Document] = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            images = page.get_images(full=True)
            documents.append(
                Document(
                    text=text,
                    metadata=DocumentMetadata(
                        source_file=str(path),
                        file_type="pdf",
                        page_number=page_num + 1,
                        total_pages=len(doc),
                        extra={"has_images": len(images) > 0},
                    ),
                )
            )
        doc.close()
        return documents

    def _load_pptx(self, path: Path) -> list[Document]:
        """Extract text per slide using python-pptx."""
        from pptx import Presentation

        prs = Presentation(str(path))
        documents: list[Document] = []
        for slide_num, slide in enumerate(prs.slides, 1):
            texts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text_frame.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = " | ".join(
                            cell.text for cell in row.cells
                        )
                        texts.append(row_text)
            if (
                slide.has_notes_slide
                and slide.notes_slide.notes_text_frame
            ):
                notes = slide.notes_slide.notes_text_frame.text
                if notes.strip():
                    texts.append(f"[Speaker Notes] {notes}")
            documents.append(
                Document(
                    text="\n".join(texts),
                    metadata=DocumentMetadata(
                        source_file=str(path),
                        file_type="pptx",
                        page_number=slide_num,
                        total_pages=len(prs.slides),
                    ),
                )
            )
        return documents

    def _load_image(self, path: Path) -> list[Document]:
        """OCR an image using PaddleOCR."""
        import os

        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        ocr = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        results = list(ocr.predict(str(path)))
        lines: list[str] = []
        if results:
            texts = results[0].get("rec_texts", [])
            lines.extend(texts)
        return [
            Document(
                text="\n".join(lines),
                metadata=DocumentMetadata(
                    source_file=str(path),
                    file_type="image",
                    page_number=1,
                    total_pages=1,
                ),
            )
        ]

    def _load_txt(self, path: Path) -> list[Document]:
        """Read plain text file."""
        text = path.read_text(encoding="utf-8")
        return [
            Document(
                text=text,
                metadata=DocumentMetadata(
                    source_file=str(path),
                    file_type="txt",
                    page_number=1,
                    total_pages=1,
                ),
            )
        ]
