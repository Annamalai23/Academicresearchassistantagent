"""Crossref API connector for scholarly source search.

API documentation: https://api.crossref.org/swagger-ui/index.html
Free, no API key required for basic usage (with polite pool).
"""

from __future__ import annotations

from typing import Any, Optional

from academic_assistant.core.models import Author, SearchResult, SourceType
from academic_assistant.sources.base import SourceAPIClient


class CrossrefClient(SourceAPIClient):
    """Client for the Crossref API (https://api.crossref.org/)."""

    BASE_URL = "https://api.crossref.org"
    SOURCE_NAME = "crossref"

    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """Search Crossref for works matching the query."""
        params: dict[str, Any] = {
            "query": query,
            "rows": min(limit, 1000),
            "sort": "relevance",
            "order": "desc",
        }
        data = self._request("/works", params=params)
        items = data.get("message", {}).get("items", [])
        return [self._parse_work(r) for r in items[:limit]]

    def fetch_by_doi(self, doi: str) -> Optional[SearchResult]:
        """Fetch a specific work by its DOI."""
        doi = doi.lower().strip()
        if doi.startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        elif doi.startswith("doi:"):
            doi = doi[4:]

        try:
            data = self._request(f"/works/{doi}")
            message = data.get("message", {})
            return self._parse_work(message)
        except Exception:
            return None

    def _parse_work(self, work: dict[str, Any]) -> SearchResult:
        """Convert a Crossref work response to a SearchResult."""
        authors: list[Author] = []
        for author_data in work.get("author", []):
            author = Author(
                given_name=author_data.get("given"),
                family_name=author_data.get("family"),
                full_name=(
                    f"{author_data.get('given', '')} {author_data.get('family', '')}"
                ).strip() or "Unknown",
                affiliation=(
                    author_data.get("affiliation", [{}])[0].get("name")
                    if author_data.get("affiliation")
                    else None
                ),
                orcid=author_data.get("ORCID", "").replace("http://orcid.org/", ""),
            )
            authors.append(author)

        # Extract DOI
        doi = None
        doi_info = work.get("DOI")
        if doi_info:
            doi = doi_info.lower()

        # Extract type
        source_type = self._map_type(work.get("type", ""))

        # Extract journal
        journal = None
        container = work.get("container-title") or work.get("journal")
        if container:
            journal = container[0] if isinstance(container, list) else str(container)

        # Extract dates
        year = None
        date_parts = work.get("published-print", {}).get("date-parts") or \
                     work.get("published-online", {}).get("date-parts") or \
                     work.get("created", {}).get("date-parts")
        if date_parts and date_parts[0]:
            year = date_parts[0][0]

        # Extract abstract
        abstract = work.get("abstract")
        if abstract:
            # Remove HTML tags from abstract
            import re
            abstract = re.sub(r"<[^>]+>", "", abstract)

        # Extract URL
        url = None
        if work.get("URL"):
            url = work["URL"]

        return SearchResult(
            source_api=self.SOURCE_NAME,
            title=work.get("title", ["Untitled"])[0] if work.get("title") else "Untitled",
            authors=authors,
            year=year,
            journal=journal,
            doi=doi,
            url=url,
            abstract=abstract,
            citation_count=work.get("is-referenced-by-count"),
            source_type=source_type,
            raw_data=work,
        )

    @staticmethod
    def _map_type(crossref_type: str) -> SourceType:
        mapping: dict[str, SourceType] = {
            "journal-article": SourceType.JOURNAL_ARTICLE,
            "proceedings-article": SourceType.CONFERENCE_PAPER,
            "book": SourceType.BOOK,
            "book-chapter": SourceType.BOOK_CHAPTER,
            "dissertation": SourceType.THESIS,
            "report": SourceType.TECHNICAL_REPORT,
            "posted-content": SourceType.PREPRINT,
            "peer-review": SourceType.OTHER,
        }
        return mapping.get(crossref_type, SourceType.OTHER)
