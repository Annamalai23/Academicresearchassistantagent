"""DOCX document parser using python-docx."""

from __future__ import annotations

from pathlib import Path

from docx import Document


class DocxParser:
    """Parse Word documents (.docx), extracting text by paragraphs."""

    SUPPORTED_EXTENSIONS = {".docx"}

    def parse(self, path: str | Path) -> tuple[str, list[dict[str, int | str]]]:
        """Extract text from a DOCX file.

        Args:
            path: Path to the .docx file.

        Returns:
            Tuple of (full_text, paragraphs).
            Paragraphs is a list of dicts with index and text.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file is not a valid DOCX.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"DOCX file not found: {path}")

        try:
            doc = Document(str(path))
        except Exception as e:
            raise ValueError(f"Failed to parse DOCX file: {e}") from e

        full_text_parts: list[str] = []
        paragraphs: list[dict[str, int | str]] = []

        for i, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if not text:
                continue
            full_text_parts.append(text)
            paragraphs.append({"index": i, "text": text})

        return "\n".join(full_text_parts), paragraphs

    def extract_metadata(self, path: str | Path) -> dict[str, str | None]:
        """Extract metadata from a DOCX file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"DOCX file not found: {path}")

        doc = Document(str(path))
        props = doc.core_properties

        return {
            "title": props.title,
            "author": props.author,
            "subject": props.subject,
            "created": str(props.created) if props.created else None,
            "modified": str(props.modified) if props.modified else None,
        }
