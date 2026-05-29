"""OpenAlex API connector for scholarly source search.

API documentation: https://docs.openalex.org/
Free, no API key required for basic usage.
"""

from __future__ import annotations

from typing import Any, Optional

from academic_assistant.core.models import Author, SearchResult, SourceType
from academic_assistant.sources.base import SourceAPIClient


class OpenAlexClient(SourceAPIClient):
    """Client for the OpenAlex API (https://api.openalex.org/)."""

    BASE_URL = "https://api.openalex.org"
    SOURCE_NAME = "openalex"

    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """Search OpenAlex for works matching the query."""
        params: dict[str, Any] = {
            "search": query,
            "per_page": min(limit, 200),
            "sort": "relevance_score:desc",
        }
        data = self._request("/works", params=params)
        results = data.get("results", [])
        return [self._parse_work(r) for r in results[:limit]]

    def fetch_by_doi(self, doi: str) -> Optional[SearchResult]:
        """Fetch a specific work by its DOI."""
        # Normalize DOI
        doi = doi.lower().strip()
        if doi.startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        elif doi.startswith("doi:"):
            doi = doi[4:]

        try:
            data = self._request(f"/works/doi:{doi}")
            return self._parse_work(data)
        except Exception:
            return None

    def _parse_work(self, work: dict[str, Any]) -> SearchResult:
        """Convert an OpenAlex work response to a SearchResult."""
        authors: list[Author] = []
        for authorship in work.get("authorships", []):
            author_data = authorship.get("author", {})
            author = Author(
                full_name=author_data.get("display_name", "Unknown"),
                orcid=authorship.get("author", {}).get("orcid"),
            )
            # Get institution from last affiliation
            institutions = authorship.get("institutions", [])
            if institutions:
                author.affiliation = institutions[0].get("display_name")
            authors.append(author)

        # Determine source type
        source_type = SourceType.OTHER
        type_str = work.get("type", "")
        if type_str in ("journal-article", "article"):
            source_type = SourceType.JOURNAL_ARTICLE
        elif type_str in ("proceedings-article", "proceedings"):
            source_type = SourceType.CONFERENCE_PAPER
        elif type_str == "book":
            source_type = SourceType.BOOK
        elif type_str in ("book-chapter", "chapter"):
            source_type = SourceType.BOOK_CHAPTER
        elif type_str == "dissertation":
            source_type = SourceType.THESIS
        elif type_str in ("preprint", "posted-content"):
            source_type = SourceType.PREPRINT

        # Extract DOI
        doi = None
        ids = work.get("ids", {})
        openalex_doi = ids.get("doi", "")
        if openalex_doi:
            doi = openalex_doi.replace("https://doi.org/", "")

        # Extract journal name
        journal = None
        primary_location = work.get("primary_location", {})
        if primary_location:
            source = primary_location.get("source", {})
            if source:
                journal = source.get("display_name")

        # Extract abstract (OpenAlex uses inverted index)
        abstract = self._decode_abstract(work.get("abstract_inverted_index"))

        return SearchResult(
            source_api=self.SOURCE_NAME,
            title=work.get("display_name", "Untitled"),
            authors=authors,
            year=work.get("publication_year"),
            journal=journal,
            doi=doi,
            url=work.get("open_access", {}).get("oa_url") or ids.get("openalex"),
            abstract=abstract,
            citation_count=work.get("cited_by_count"),
            relevance_score=work.get("relevance_score"),
            source_type=source_type,
            raw_data=work,
        )

    @staticmethod
    def _decode_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
        """Decode OpenAlex's inverted index abstract format."""
        if not inverted_index:
            return None

        # Build word-position map
        word_positions: list[tuple[int, str]] = []
        for word, positions in inverted_index.items():
            for pos in positions:
                word_positions.append((pos, word))

        # Sort by position and join
        word_positions.sort()
        return " ".join(word for _, word in word_positions)
