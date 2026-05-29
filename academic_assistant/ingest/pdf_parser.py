"""PDF document parser using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF


class PDFParser:
    """Parse PDF documents, extracting text page by page."""

    SUPPORTED_EXTENSIONS = {".pdf"}

    def parse(self, path: str | Path) -> tuple[str, list[dict[str, int | str]]]:
        """Extract text from a PDF file.

        Args:
            path: Path to the PDF file.

        Returns:
            Tuple of (full_text, page_metadata).
            Page metadata is a list of dicts with page number and text.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file is not a valid PDF.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {path}")

        doc = fitz.open(str(path))
        full_text_parts: list[str] = []
        pages: list[dict[str, int | str]] = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            full_text_parts.append(text)
            pages.append({"page": page_num + 1, "text": text})

        doc.close()

        return "\n".join(full_text_parts), pages

    def extract_metadata(self, path: str | Path) -> dict[str, str | int | None]:
        """Extract metadata from a PDF file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        doc = fitz.open(str(path))
        metadata = doc.metadata or {}
        result: dict[str, str | int | None] = {
            "title": metadata.get("title"),
            "author": metadata.get("author"),
            "subject": metadata.get("subject"),
            "page_count": len(doc),
        }
        doc.close()
        return result
