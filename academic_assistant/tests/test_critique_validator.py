"""Tests for citation and claim validation."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from academic_assistant.core.models import (
    SourceRecord,
    TextChunk,
    ValidationReport,
)
from academic_assistant.critique.validator import (
    BRACKET_CITATION_PATTERN,
    CITATION_KEY_PATTERN,
    PAREN_CITATION_PATTERN,
    CitationValidator,
    ClaimValidator,
)

# ──────────────────────────────────────────────
#  CitationValidator Tests
# ──────────────────────────────────────────────


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    return storage


@pytest.fixture
def sample_sources() -> list[SourceRecord]:
    return [
        SourceRecord(
            title="Deep Learning in Education",
            doi="10.1234/edu.2023.001",
            arxiv_id="2301.12345",
        ),
        SourceRecord(
            title="AI for Personalized Learning",
            doi="10.1234/ai.2023.002",
        ),
    ]


class TestCitationValidator:
    """Tests for CitationValidator."""

    def test_init(self, mock_storage: MagicMock) -> None:
        validator = CitationValidator(storage=mock_storage)
        assert validator.storage == mock_storage

    def test_check_citations_resolved(
        self, mock_storage: MagicMock, sample_sources: list[SourceRecord]
    ) -> None:
        mock_storage.list_sources.return_value = sample_sources

        text = (
            "Recent work on deep learning @2301.12345 shows promising results "
            "in educational settings (Smith, 2023). The study @10.1234/ai.2023.002 "
            "also demonstrates significant improvements."
        )

        validator = CitationValidator(storage=mock_storage)
        report = validator.check_citations(
            project_id="test-project",
            text_content=text,
        )

        assert isinstance(report, ValidationReport)
        assert len(report.citations_checked) >= 2

        resolved = [c for c in report.citations_checked if c.resolved]

        assert len(resolved) >= 2
        assert any(c.doi for c in resolved)

    def test_check_citations_missing(
        self, mock_storage: MagicMock, sample_sources: list[SourceRecord]
    ) -> None:
        mock_storage.list_sources.return_value = sample_sources

        text = (
            "This work builds on @nonexistent2023 and @missing2024 "
            "as well as established methods."
        )

        validator = CitationValidator(storage=mock_storage)
        report = validator.check_citations(
            project_id="test-project",
            text_content=text,
        )

        missing = [c for c in report.citations_checked if not c.resolved]
        assert len(missing) >= 2
        assert len(report.missing_citations) >= 2

    def test_check_citations_no_text_raises_error(
        self, mock_storage: MagicMock
    ) -> None:
        validator = CitationValidator(storage=mock_storage)

        with pytest.raises(ValueError, match="No text content"):
            validator.check_citations(project_id="test-project")

    def test_check_citations_empty_text(
        self, mock_storage: MagicMock
    ) -> None:
        mock_storage.list_sources.return_value = []

        validator = CitationValidator(storage=mock_storage)
        report = validator.check_citations(
            project_id="test-project",
            text_content="",
        )

        assert len(report.citations_checked) == 0

    def test_extract_citation_keys(self) -> None:
        text = "See @author2023 and @doe_2024 for details. Also @smith_2025."
        keys = CitationValidator._extract_citation_keys(text)
        assert len(keys) == 3
        assert "@author2023" in keys
        assert "@doe_2024" in keys
        assert "@smith_2025" in keys

    def test_extract_paren_citations(self) -> None:
        text = "Prior work (Smith, 2023) shows... (Doe et al., 2024)"
        citations = CitationValidator._extract_paren_citations(text)
        assert len(citations) == 2

    def test_citation_patterns(self) -> None:
        text = (
            "Citation key @author2023. "
            "Parenthetical (Smith, 2023). "
            "Bracket citation [1, 2]."
        )
        assert len(CITATION_KEY_PATTERN.findall(text)) == 1
        assert len(PAREN_CITATION_PATTERN.findall(text)) >= 1
        assert len(BRACKET_CITATION_PATTERN.findall(text)) >= 1


# ──────────────────────────────────────────────
#  ClaimValidator Tests
# ──────────────────────────────────────────────


class TestClaimValidator:
    """Tests for ClaimValidator."""

    def test_init(self, mock_storage: MagicMock) -> None:
        validator = ClaimValidator(storage=mock_storage)
        assert validator.storage == mock_storage

    def test_validate_claims_supported(
        self, mock_storage: MagicMock
    ) -> None:
        chunk_id = uuid4()
        doc_id = uuid4()
        proj_id = uuid4()

        chunks = [
            TextChunk(
                id=chunk_id,
                document_id=doc_id,
                project_id=proj_id,
                chunk_index=0,
                text="Our results demonstrate significant improvement in outcomes.",
                embedding=[0.1, 0.2, 0.3],
            ),
        ]

        mock_storage.get_all_project_chunks_with_embeddings.return_value = chunks

        text = (
            "This study demonstrates significant improvement in outcomes. "
            "The methodology follows established practices. "
            "Our analysis shows promising results for the proposed approach."
        )

        validator = ClaimValidator(storage=mock_storage)

        mock_vec = MagicMock()
        mock_vec.search_project_chunks.return_value = [(chunks[0], 0.85)]
        validator.vector_store = mock_vec

        report = validator.validate_claims(
            project_id=str(proj_id),
            text_content=text,
            max_claims=5,
        )

        assert isinstance(report, ValidationReport)
        assert len(report.claims_checked) > 0
        assert any(c.supported for c in report.claims_checked)

    def test_validate_claims_no_chunks(
        self, mock_storage: MagicMock
    ) -> None:
        mock_storage.get_all_project_chunks_with_embeddings.return_value = []

        validator = ClaimValidator(storage=mock_storage)

        with pytest.raises(ValueError, match="No chunks with embeddings"):
            validator.validate_claims(
                project_id="test-project",
                text_content="Some text with claims.",
            )

    def test_extract_claims(self) -> None:
        text = (
            "This paper explores the topic. "
            "Our results show significant improvement in learning outcomes. "
            "The weather is nice today. "
            "We argue that this approach is superior to existing methods. "
            "This is a short sentence."
        )
        claims = ClaimValidator._extract_claims(text, max_claims=10)
        assert len(claims) >= 2
        assert any("show" in c.lower() for c in claims)
        assert any("argue" in c.lower() for c in claims)

    def test_extract_claims_no_markers(self) -> None:
        text = (
            "The quick brown fox jumps over the lazy dog. "
            "It was a dark and stormy night in the laboratory."
        )
        claims = ClaimValidator._extract_claims(text, max_claims=10)
        assert len(claims) == 0

    def test_extract_claims_respects_max(self) -> None:
        text = (
            "Our results show finding one. "
            "Our results show finding two. "
            "Our results show finding three. "
            "Our results show finding four. "
            "Our results show finding five. "
        )
        claims = ClaimValidator._extract_claims(text, max_claims=3)
        assert len(claims) == 3

    def test_validate_claims_no_text_raises_error(
        self, mock_storage: MagicMock
    ) -> None:
        validator = ClaimValidator(storage=mock_storage)

        with pytest.raises(ValueError, match="No text content"):
            validator.validate_claims(project_id="test-project")
