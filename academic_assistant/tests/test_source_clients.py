"""Tests for source API client connectors."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from academic_assistant.core.models import SearchResult, SourceType
from academic_assistant.sources.base import SourceAPIClient
from academic_assistant.sources.crossref import CrossrefClient
from academic_assistant.sources.openalex import OpenAlexClient
from academic_assistant.sources.semantic_scholar import SemanticScholarClient

# ──────────────────────────────────────────────
#  SourceAPIClient (Base) Tests
# ──────────────────────────────────────────────


class TestSourceAPIClient:
    """Tests for the base SourceAPIClient ABC."""

    def test_cannot_instantiate_abstract(self) -> None:
        """Base class should not be instantiable directly."""
        with pytest.raises(TypeError):
            SourceAPIClient()  # type: ignore[abstract]

    def test_default_headers(self) -> None:
        class TestClient(SourceAPIClient):
            BASE_URL = "https://example.com"
            SOURCE_NAME = "test"

            def search(self, query: str, limit: int = 10) -> list[SearchResult]:
                return []

            def fetch_by_doi(self, doi: str) -> None:
                return None

        client = TestClient()
        headers = client._default_headers()
        assert "User-Agent" in headers
        assert "Accept" in headers
        assert headers["Accept"] == "application/json"

    def test_build_client(self) -> None:
        class TestClient(SourceAPIClient):
            BASE_URL = "https://example.com"
            SOURCE_NAME = "test"

            def search(self, query: str, limit: int = 10) -> list[SearchResult]:
                return []

            def fetch_by_doi(self, doi: str) -> None:
                return None

        client = TestClient(timeout_seconds=15, max_retries=3)
        assert client.timeout_seconds == 15
        assert client.max_retries == 3

    def test_request_retry_on_429(self) -> None:
        """Test that 429 responses trigger retry."""
        class TestClient(SourceAPIClient):
            BASE_URL = "https://example.com"
            SOURCE_NAME = "test"

            def search(self, query: str, limit: int = 10) -> list[SearchResult]:
                return []

            def fetch_by_doi(self, doi: str) -> None:
                return None

        mock_resp_429 = MagicMock(spec=httpx.Response)
        mock_resp_429.status_code = 429
        mock_resp_429.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Too Many Requests", request=MagicMock(), response=mock_resp_429
        )

        mock_resp_200 = MagicMock(spec=httpx.Response)
        mock_resp_200.status_code = 200
        mock_resp_200.json.return_value = {"message": "ok"}

        client = TestClient(max_retries=2)

        with patch.object(client, "_build_client") as mock_builder:
            mock_client = MagicMock(spec=httpx.Client)
            # First call 429, second call 200
            mock_client.get.side_effect = [mock_resp_429, mock_resp_200]
            mock_builder.return_value.__enter__.return_value = mock_client

            result = client._request("/test")
            assert result == {"message": "ok"}
            assert mock_client.get.call_count == 2

    def test_request_fails_after_max_retries(self) -> None:
        class TestClient(SourceAPIClient):
            BASE_URL = "https://example.com"
            SOURCE_NAME = "test"

            def search(self, query: str, limit: int = 10) -> list[SearchResult]:
                return []

            def fetch_by_doi(self, doi: str) -> None:
                return None

        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 500
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server Error", request=MagicMock(), response=mock_resp
        )

        client = TestClient(max_retries=1)

        with patch.object(client, "_build_client") as mock_builder:
            mock_httpx = MagicMock(spec=httpx.Client)
            mock_httpx.get.return_value = mock_resp
            mock_builder.return_value.__enter__.return_value = mock_httpx

            # HTTPStatusError is re-raised for non-429 errors
            with pytest.raises(httpx.HTTPStatusError):
                client._request("/test")


# ──────────────────────────────────────────────
#  OpenAlexClient Tests
# ──────────────────────────────────────────────


class TestOpenAlexClient:
    """Tests for OpenAlexClient."""

    def test_init(self) -> None:
        client = OpenAlexClient()
        assert client.BASE_URL == "https://api.openalex.org"
        assert client.SOURCE_NAME == "openalex"

    def test_parse_work_journal_article(self) -> None:
        client = OpenAlexClient()
        work = {
            "display_name": "Deep Learning in Medical Imaging",
            "publication_year": 2023,
            "cited_by_count": 42,
            "relevance_score": 0.95,
            "type": "journal-article",
            "authorships": [
                {
                    "author": {
                        "display_name": "John Smith",
                        "orcid": "0000-0001-2345-6789",
                    },
                    "institutions": [
                        {"display_name": "MIT"},
                    ],
                },
            ],
            "ids": {
                "doi": "https://doi.org/10.1234/jmai.2023.001",
                "openalex": "https://openalex.org/W123456789",
            },
            "primary_location": {
                "source": {
                    "display_name": "Journal of Medical AI",
                },
            },
            "open_access": {
                "oa_url": "https://example.com/paper.pdf",
            },
            "abstract_inverted_index": {
                "Deep": [0],
                "learning": [1],
                "transforms": [2],
                "medicine": [3],
            },
        }

        result = client._parse_work(work)
        assert isinstance(result, SearchResult)
        assert result.title == "Deep Learning in Medical Imaging"
        assert result.year == 2023
        assert result.citation_count == 42
        assert result.relevance_score == 0.95
        assert result.source_type == SourceType.JOURNAL_ARTICLE
        assert result.journal == "Journal of Medical AI"
        assert result.doi == "10.1234/jmai.2023.001"
        assert result.abstract == "Deep learning transforms medicine"
        assert len(result.authors) == 1
        assert result.authors[0].full_name == "John Smith"
        assert result.authors[0].orcid == "0000-0001-2345-6789"
        assert result.authors[0].affiliation == "MIT"

    def test_parse_work_book(self) -> None:
        client = OpenAlexClient()
        work = {
            "display_name": "A Comprehensive Book",
            "publication_year": 2022,
            "type": "book",
            "authorships": [],
            "ids": {},
            "primary_location": {},
        }
        result = client._parse_work(work)
        assert result.source_type == SourceType.BOOK

    def test_parse_work_conference(self) -> None:
        client = OpenAlexClient()
        work = {
            "display_name": "Conference Paper",
            "publication_year": 2023,
            "type": "proceedings-article",
            "authorships": [],
            "ids": {},
            "primary_location": {},
        }
        result = client._parse_work(work)
        assert result.source_type == SourceType.CONFERENCE_PAPER

    def test_parse_work_dissertation(self) -> None:
        client = OpenAlexClient()
        work = {
            "display_name": "PhD Thesis",
            "publication_year": 2023,
            "type": "dissertation",
            "authorships": [],
            "ids": {},
            "primary_location": {},
        }
        result = client._parse_work(work)
        assert result.source_type == SourceType.THESIS

    def test_decode_abstract_none(self) -> None:
        assert OpenAlexClient._decode_abstract(None) is None

    def test_decode_abstract_empty(self) -> None:
        assert OpenAlexClient._decode_abstract({}) is None

    def test_decode_abstract_valid(self) -> None:
        inverted = {
            "Hello": [0],
            "world": [1],
            "test": [2],
        }
        result = OpenAlexClient._decode_abstract(inverted)
        assert result == "Hello world test"

    def test_decode_abstract_with_gaps(self) -> None:
        inverted = {
            "Word": [2, 5],
            "Another": [0, 3],
        }
        result = OpenAlexClient._decode_abstract(inverted)
        assert result == "Another Word Another Word"

    def test_fetch_by_doi_normalize(self) -> None:
        """Test DOI normalization in fetch_by_doi."""
        client = OpenAlexClient()

        # Test that it calls _request with normalized DOI
        with patch.object(client, "_request") as mock_request:
            mock_request.return_value = {
                "display_name": "Test",
                "publication_year": 2023,
                "type": "article",
                "authorships": [],
                "ids": {},
                "primary_location": {},
            }
            result = client.fetch_by_doi("10.1234/test.001")
            assert result is not None
            mock_request.assert_called_once_with("/works/doi:10.1234/test.001")

    def test_fetch_by_doi_with_prefix(self) -> None:
        client = OpenAlexClient()

        with patch.object(client, "_request") as mock_request:
            mock_request.return_value = {
                "display_name": "Test",
                "publication_year": 2023,
                "type": "article",
                "authorships": [],
                "ids": {},
                "primary_location": {},
            }
            result = client.fetch_by_doi("https://doi.org/10.1234/test.001")
            assert result is not None
            mock_request.assert_called_once_with("/works/doi:10.1234/test.001")

    def test_fetch_by_doi_with_doi_prefix(self) -> None:
        client = OpenAlexClient()

        with patch.object(client, "_request") as mock_request:
            mock_request.return_value = {
                "display_name": "Test",
                "publication_year": 2023,
                "type": "article",
                "authorships": [],
                "ids": {},
                "primary_location": {},
            }
            result = client.fetch_by_doi("doi:10.1234/test.001")
            assert result is not None
            mock_request.assert_called_once_with("/works/doi:10.1234/test.001")

    def test_fetch_by_doi_not_found(self) -> None:
        client = OpenAlexClient()
        with patch.object(client, "_request") as mock_request:
            mock_request.side_effect = Exception("Not found")
            result = client.fetch_by_doi("10.1234/nonexistent")
            assert result is None


# ──────────────────────────────────────────────
#  CrossrefClient Tests
# ──────────────────────────────────────────────


class TestCrossrefClient:
    """Tests for CrossrefClient."""

    def test_init(self) -> None:
        client = CrossrefClient()
        assert client.BASE_URL == "https://api.crossref.org"
        assert client.SOURCE_NAME == "crossref"

    def test_parse_work_journal_article(self) -> None:
        client = CrossrefClient()
        work = {
            "title": ["AI in Education: A Review"],
            "author": [
                {
                    "given": "John",
                    "family": "Smith",
                    "ORCID": "http://orcid.org/0000-0001-2345-6789",
                    "affiliation": [{"name": "MIT"}],
                },
            ],
            "container-title": ["Journal of Educational AI"],
            "volume": "15",
            "issue": "3",
            "page": "100-120",
            "DOI": "10.1234/edu.2023.001",
            "published-print": {"date-parts": [[2023, 5, 1]]},
            "type": "journal-article",
            "URL": "https://doi.org/10.1234/edu.2023.001",
            "is-referenced-by-count": 25,
            "abstract": "<jats:p>This paper reviews AI in education.</jats:p>",
        }

        result = client._parse_work(work)
        assert isinstance(result, SearchResult)
        assert result.title == "AI in Education: A Review"
        assert result.year == 2023
        assert result.citation_count == 25
        assert result.source_type == SourceType.JOURNAL_ARTICLE
        assert result.journal == "Journal of Educational AI"
        assert result.doi == "10.1234/edu.2023.001"
        assert len(result.authors) == 1
        assert result.authors[0].given_name == "John"
        assert result.authors[0].family_name == "Smith"
        assert result.authors[0].orcid == "0000-0001-2345-6789"
        assert result.authors[0].affiliation == "MIT"
        assert result.abstract is not None
        assert result.abstract is not None
        assert "ai in education" in result.abstract.lower()

    def test_parse_work_book(self) -> None:
        client = CrossrefClient()
        work = {
            "title": ["A Comprehensive Book"],
            "author": [{"given": "Jane", "family": "Doe"}],
            "type": "book",
            "DOI": "10.1234/book.2022",
            "published-print": {"date-parts": [[2022]]},
        }
        result = client._parse_work(work)
        assert result.source_type == SourceType.BOOK

    def test_parse_work_no_title(self) -> None:
        client = CrossrefClient()
        work = {
            "author": [],
            "type": "journal-article",
        }
        result = client._parse_work(work)
        assert result.title == "Untitled"

    def test_parse_work_date_fallback(self) -> None:
        client = CrossrefClient()
        work = {
            "title": ["Test"],
            "author": [],
            "type": "journal-article",
            "created": {"date-parts": [[2023, 1, 1]]},
        }
        result = client._parse_work(work)
        assert result.year == 2023

    def test_parse_work_missing_year(self) -> None:
        client = CrossrefClient()
        work = {
            "title": ["No Date"],
            "author": [],
            "type": "journal-article",
        }
        result = client._parse_work(work)
        assert result.year is None

    def test_map_type(self) -> None:
        assert CrossrefClient._map_type("journal-article") == SourceType.JOURNAL_ARTICLE
        assert CrossrefClient._map_type("proceedings-article") == SourceType.CONFERENCE_PAPER
        assert CrossrefClient._map_type("book") == SourceType.BOOK
        assert CrossrefClient._map_type("book-chapter") == SourceType.BOOK_CHAPTER
        assert CrossrefClient._map_type("dissertation") == SourceType.THESIS
        assert CrossrefClient._map_type("report") == SourceType.TECHNICAL_REPORT
        assert CrossrefClient._map_type("posted-content") == SourceType.PREPRINT
        assert CrossrefClient._map_type("unknown") == SourceType.OTHER

    def test_fetch_by_doi(self) -> None:
        client = CrossrefClient()
        with patch.object(client, "_request") as mock_request:
            mock_request.return_value = {
                "message": {
                    "title": ["Test"],
                    "author": [],
                    "type": "journal-article",
                    "DOI": "10.1234/test",
                },
            }
            result = client.fetch_by_doi("10.1234/test")
            assert result is not None
            assert result.title == "Test"

    def test_fetch_by_doi_not_found(self) -> None:
        client = CrossrefClient()
        with patch.object(client, "_request") as mock_request:
            mock_request.side_effect = Exception("Not found")
            result = client.fetch_by_doi("10.1234/nonexistent")
            assert result is None


# ──────────────────────────────────────────────
#  SemanticScholarClient Tests
# ──────────────────────────────────────────────


class TestSemanticScholarClient:
    """Tests for SemanticScholarClient."""

    def test_init(self) -> None:
        client = SemanticScholarClient()
        assert client.BASE_URL == "https://api.semanticscholar.org/graph/v1"
        assert client.SOURCE_NAME == "semantic_scholar"

    def test_parse_paper_journal_article(self) -> None:
        client = SemanticScholarClient()
        paper = {
            "title": "Deep Learning in Science",
            "year": 2023,
            "citationCount": 50,
            "url": "https://semanticscholar.org/paper/abc123",
            "abstract": "This paper explores deep learning applications.",
            "authors": [
                {"name": "John Smith", "givenName": "John", "familyName": "Smith"},
                {"name": "Jane Doe"},
            ],
            "externalIds": {
                "DOI": "10.1234/dl.2023.001",
            },
            "journal": {
                "name": "Journal of Deep Learning",
            },
            "publicationTypes": ["JournalArticle"],
            "openAccessPdf": {"url": "https://example.com/paper.pdf"},
        }

        result = client._parse_paper(paper)
        assert isinstance(result, SearchResult)
        assert result.title == "Deep Learning in Science"
        assert result.year == 2023
        assert result.citation_count == 50
        assert result.source_type == SourceType.JOURNAL_ARTICLE
        assert result.journal == "Journal of Deep Learning"
        assert result.doi == "10.1234/dl.2023.001"
        assert result.abstract == "This paper explores deep learning applications."
        assert len(result.authors) == 2
        assert result.authors[0].full_name == "John Smith"
        assert result.authors[0].given_name == "John"
        assert result.authors[0].family_name == "Smith"

    def test_parse_paper_conference(self) -> None:
        client = SemanticScholarClient()
        paper = {
            "title": "Conference Paper",
            "year": 2023,
            "citationCount": 10,
            "authors": [],
            "externalIds": {},
            "publicationTypes": ["Conference"],
        }
        result = client._parse_paper(paper)
        assert result.source_type == SourceType.CONFERENCE_PAPER

    def test_parse_paper_minimal(self) -> None:
        client = SemanticScholarClient()
        paper = {
            "title": "Minimal Paper",
            "authors": [],
            "externalIds": {},
        }
        result = client._parse_paper(paper)
        assert result.title == "Minimal Paper"
        assert result.year is None

    def test_parse_paper_no_external_ids(self) -> None:
        client = SemanticScholarClient()
        paper = {
            "title": "No IDs",
            "authors": [],
            "externalIds": {},
        }
        result = client._parse_paper(paper)
        assert result.doi is None

    def test_fetch_by_doi(self) -> None:
        client = SemanticScholarClient()
        with patch.object(client, "_request") as mock_request:
            mock_request.return_value = {
                "title": "Test Paper",
                "authors": [],
                "externalIds": {"DOI": "10.1234/test"},
                "publicationTypes": [],
            }
            result = client.fetch_by_doi("10.1234/test")
            assert result is not None
            assert result.title == "Test Paper"

    def test_fetch_by_doi_not_found(self) -> None:
        client = SemanticScholarClient()
        with patch.object(client, "_request") as mock_request:
            mock_request.side_effect = Exception("Not found")
            result = client.fetch_by_doi("10.1234/nonexistent")
            assert result is None

    def test_search_fields(self) -> None:
        """Verify the SEARCH_FIELDS list contains expected fields."""
        client = SemanticScholarClient()
        assert "title" in client.SEARCH_FIELDS
        assert "authors" in client.SEARCH_FIELDS
        assert "year" in client.SEARCH_FIELDS
        assert "citationCount" in client.SEARCH_FIELDS
