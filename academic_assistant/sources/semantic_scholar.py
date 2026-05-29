"""Semantic Scholar API connector for scholarly source search.

API documentation: https://api.semanticscholar.org/api-docs/
Free, no API key required for basic usage (rate limited).
"""

from __future__ import annotations

from typing import Any, Optional

from academic_assistant.core.models import Author, SearchResult, SourceType
from academic_assistant.sources.base import SourceAPIClient


class SemanticScholarClient(SourceAPIClient):
    """Client for the Semantic Scholar API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"
    SOURCE_NAME = "semantic_scholar"

    # Fields to request for paper search
    SEARCH_FIELDS = [
        "title",
        "authors",
        "year",
        "journal",
        "externalIds",
        "abstract",
        "citationCount",
        "url",
        "publicationTypes",
        "openAccessPdf",
    ]

    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """Search Semantic Scholar for papers matching the query."""
        params: dict[str, Any] = {
            "query": query,
            "limit": min(limit, 100),
            "fields": ",".join(self.SEARCH_FIELDS),
        }
        data = self._request("/paper/search", params=params)
        results = data.get("data", [])
        return [self._parse_paper(r) for r in results[:limit]]

    def fetch_by_doi(self, doi: str) -> Optional[SearchResult]:
        """Fetch a specific paper by its DOI."""
        doi = doi.lower().strip()
        if doi.startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        elif doi.startswith("doi:"):
            doi = doi[4:]

        try:
            data = self._request(
                f"/paper/DOI:{doi}",
                params={"fields": ",".join(self.SEARCH_FIELDS)},
            )
            return self._parse_paper(data)
        except Exception:
            return None

    def _parse_paper(self, paper: dict[str, Any]) -> SearchResult:
        """Convert a Semantic Scholar paper response to a SearchResult."""
        authors: list[Author] = []
        for author_data in paper.get("authors", []):
            author = Author(
                full_name=author_data.get("name", "Unknown"),
                given_name=author_data.get("givenName"),
                family_name=author_data.get("familyName"),
            )
            authors.append(author)

        # Extract external IDs
        ext_ids = paper.get("externalIds", {})
        doi = ext_ids.get("DOI", "").lower() or None

        # Extract journal
        journal = None
        journal_data = paper.get("journal")
        if journal_data:
            journal = journal_data.get("name") or journal_data.get("pages")

        # Extract type
        source_type = SourceType.OTHER
        pub_types = paper.get("publicationTypes") or []
        if "JournalArticle" in pub_types:
            source_type = SourceType.JOURNAL_ARTICLE
        elif "Conference" in pub_types:
            source_type = SourceType.CONFERENCE_PAPER
        elif "Book" in pub_types:
            source_type = SourceType.BOOK
        elif "Review" in pub_types:
            source_type = SourceType.JOURNAL_ARTICLE

        return SearchResult(
            source_api=self.SOURCE_NAME,
            title=paper.get("title", "Untitled"),
            authors=authors,
            year=paper.get("year"),
            journal=journal,
            doi=doi,
            url=paper.get("url"),
            abstract=paper.get("abstract"),
            citation_count=paper.get("citationCount"),
            source_type=source_type,
            raw_data=paper,
        )
