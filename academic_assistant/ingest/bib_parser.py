"""BibTeX file parser using bibtexparser."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import bibtexparser as _bibtexparser

from academic_assistant.core.models import Author, SourceRecord, SourceType


class BibParser:
    """Parse BibTeX files, extracting source records."""

    SUPPORTED_EXTENSIONS = {".bib"}

    def parse(self, path: str | Path) -> list[SourceRecord]:
        """Parse a BibTeX file and return a list of source records.

        Args:
            path: Path to the .bib file.

        Returns:
            List of SourceRecord objects.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If parsing fails.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"BibTeX file not found: {path}")

        with open(path) as f:
            bib_data = _bibtexparser.parse_string(f.read())  # type: ignore[attr-defined]

        sources: list[SourceRecord] = []
        for entry in bib_data.entries:
            try:
                source = self._entry_to_source(entry)
                sources.append(source)
            except Exception:
                # Skip malformed entries
                continue

        return sources

    def _entry_to_source(self, entry: Any) -> SourceRecord:
        """Convert a bibtexparser Entry to a SourceRecord."""
        fields = {f.key: f.value for f in entry.fields}
        entry_type = entry.entry_type

        source_type = self._map_entry_type(entry_type)
        authors = self._parse_authors(fields.get("author", ""))
        year = self._parse_year(fields)

        return SourceRecord(
            title=fields.get("title", entry.key or "Untitled"),
            authors=authors,
            year=year,
            journal=fields.get("journal"),
            volume=fields.get("volume"),
            issue=fields.get("number"),
            pages=fields.get("pages"),
            doi=fields.get("doi"),
            isbn=fields.get("isbn"),
            publisher=fields.get("publisher"),
            url=fields.get("url"),
            abstract=fields.get("abstract"),
            keywords=self._parse_keywords(fields.get("keywords", "")),
            source_type=source_type,
            notes=entry.key or "",
        )

    @staticmethod
    def _map_entry_type(entry_type: str) -> SourceType:
        mapping: dict[str, SourceType] = {
            "article": SourceType.JOURNAL_ARTICLE,
            "inproceedings": SourceType.CONFERENCE_PAPER,
            "conference": SourceType.CONFERENCE_PAPER,
            "book": SourceType.BOOK,
            "incollection": SourceType.BOOK_CHAPTER,
            "inbook": SourceType.BOOK_CHAPTER,
            "phdthesis": SourceType.THESIS,
            "mastersthesis": SourceType.THESIS,
            "techreport": SourceType.TECHNICAL_REPORT,
            "unpublished": SourceType.PREPRINT,
        }
        return mapping.get(entry_type.lower(), SourceType.OTHER)

    @staticmethod
    def _parse_authors(author_str: str) -> list[Author]:
        if not author_str:
            return []
        authors: list[Author] = []
        for part in author_str.split(" and "):
            part = part.strip()
            if not part:
                continue
            # Handle "Last, First" format
            if "," in part:
                parts = [p.strip() for p in part.split(",", 1)]
                author = Author(
                    family_name=parts[0],
                    given_name=parts[1] if len(parts) > 1 else None,
                    full_name=part,
                )
            else:
                # Handle "First Last" format
                name_parts = part.split()
                if len(name_parts) >= 2:
                    author = Author(
                        given_name=name_parts[0],
                        family_name=name_parts[-1],
                        full_name=part,
                    )
                else:
                    author = Author(full_name=part)
            authors.append(author)
        return authors

    @staticmethod
    def _parse_year(fields: dict[str, str]) -> Optional[int]:
        year_str = fields.get("year", "")
        if year_str.isdigit():
            return int(year_str)
        return None

    @staticmethod
    def _parse_keywords(keyword_str: str) -> list[str]:
        if not keyword_str:
            return []
        return [k.strip() for k in keyword_str.split(",") if k.strip()]
