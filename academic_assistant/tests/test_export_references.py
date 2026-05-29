"""Tests for the reference formatting module."""

from __future__ import annotations

import pytest

from academic_assistant.core.models import Author, CitationStyle, SourceRecord, SourceType
from academic_assistant.export.references import ReferenceFormatter


@pytest.fixture
def formatter() -> ReferenceFormatter:
    return ReferenceFormatter()


@pytest.fixture
def journal_article() -> SourceRecord:
    return SourceRecord(
        title="Deep Learning in Medical Imaging: A Survey",
        authors=[
            Author(full_name="John Smith", family_name="Smith", given_name="John"),
            Author(full_name="Jane Doe", family_name="Doe", given_name="Jane"),
        ],
        year=2023,
        journal="Journal of Medical AI",
        volume="15",
        issue="3",
        pages="100-120",
        doi="10.1234/jmai.2023.001",
        source_type=SourceType.JOURNAL_ARTICLE,
    )


@pytest.fixture
def book() -> SourceRecord:
    return SourceRecord(
        title="Introduction to Deep Learning",
        authors=[Author(full_name="Jane Doe", family_name="Doe", given_name="Jane")],
        year=2022,
        publisher="Academic Press",
        isbn="978-0-123-45678-9",
        source_type=SourceType.BOOK,
    )


@pytest.fixture
def conference_paper() -> SourceRecord:
    return SourceRecord(
        title="A Novel Approach to NLP",
        authors=[
            Author(full_name="Alice Johnson", family_name="Johnson", given_name="Alice"),
            Author(full_name="Bob Wilson", family_name="Wilson", given_name="Bob"),
            Author(full_name="Charlie Brown", family_name="Brown", given_name="Charlie"),
        ],
        year=2023,
        journal="Proceedings of the ACL Conference",
        pages="200-215",
        doi="10.1234/acl.2023.015",
        source_type=SourceType.CONFERENCE_PAPER,
    )


class TestAPAFormatting:
    """APA 7th edition citation style tests."""

    def test_journal_article(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_citation(journal_article, CitationStyle.APA)
        assert "Smith" in result
        assert "Doe" in result
        assert "(2023)" in result
        assert "Deep Learning in Medical Imaging" in result
        assert "Journal of Medical AI" in result
        assert "10.1234/jmai.2023.001" in result

    def test_book(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_citation(book, CitationStyle.APA)
        assert "Doe" in result
        assert "(2022)" in result
        assert "Introduction to Deep Learning" in result
        assert "Academic Press" in result

    def test_inline(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_inline(journal_article, CitationStyle.APA)
        assert "Smith" in result
        assert "Doe" in result
        assert "2023" in result
        assert result.startswith("(")
        assert result.endswith(")")

    def test_inline_with_page(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_inline(journal_article, CitationStyle.APA, page="42")
        assert "p. 42" in result

    def test_bibliography(self, formatter: ReferenceFormatter, journal_article: SourceRecord, book: SourceRecord) -> None:
        result = formatter.format_bibliography([book, journal_article], CitationStyle.APA)
        # Should be sorted alphabetically
        book_pos = result.find("Doe J. (2022)")
        article_pos = result.find("Doe J. (2023)")
        assert article_pos > book_pos  # 2023 after 2022

    def test_single_author(self, formatter: ReferenceFormatter) -> None:
        source = SourceRecord(
            title="Single Author Paper",
            authors=[Author(full_name="John Smith", family_name="Smith", given_name="John")],
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
        )
        result = formatter.format_citation(source, CitationStyle.APA)
        assert "Smith" in result


class TestChicagoFormatting:
    """Chicago 17th edition citation style tests."""

    def test_journal_article(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_citation(journal_article, CitationStyle.CHICAGO)
        assert "Smith" in result
        assert "Doe" in result
        assert "2023" in result
        assert "Journal of Medical AI" in result

    def test_book(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_citation(book, CitationStyle.CHICAGO)
        assert "Doe" in result
        assert "Academic Press" in result
        assert "2022" in result

    def test_inline(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_inline(book, CitationStyle.CHICAGO)
        assert "Doe" in result
        assert "2022" in result


class TestMLAFormatting:
    """MLA 9th edition citation style tests."""

    def test_journal_article(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_citation(journal_article, CitationStyle.MLA)
        assert "Smith" in result
        assert "Journal of Medical AI" in result

    def test_book(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_citation(book, CitationStyle.MLA)
        assert "Doe" in result
        assert "Academic Press" in result
        assert "2022" in result

    def test_inline(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_inline(book, CitationStyle.MLA)
        assert "Doe" in result


class TestIEEEFormatting:
    """IEEE citation style tests."""

    def test_journal_article(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_citation(journal_article, CitationStyle.IEEE)
        assert "Smith" in result
        assert "J. Med. AI" in result or "Journal of Medical AI" in result

    def test_book(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_citation(book, CitationStyle.IEEE)
        assert "Doe" in result
        assert "Academic Press" in result

    def test_inline(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_inline(journal_article, CitationStyle.IEEE)
        assert result.startswith("[")
        assert result.endswith("]")


class TestVancouverFormatting:
    """Vancouver citation style tests."""

    def test_journal_article(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_citation(journal_article, CitationStyle.VANCOUVER)
        assert "Smith" in result
        assert "Jour. O Medi. AI" in result

    def test_book(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_citation(book, CitationStyle.VANCOUVER)
        assert "Doe" in result
        assert "Academic Press" in result

    def test_inline(self, formatter: ReferenceFormatter, journal_article: SourceRecord) -> None:
        result = formatter.format_inline(journal_article, CitationStyle.VANCOUVER)
        assert result.startswith("(")
        assert result.endswith(")")


class TestEdgeCases:
    """Edge case tests for reference formatting."""

    def test_no_authors(self, formatter: ReferenceFormatter) -> None:
        source = SourceRecord(
            title="Anonymous Work",
            authors=[],
            year=2020,
            source_type=SourceType.BOOK,
        )
        result = formatter.format_citation(source, CitationStyle.APA)
        assert "Unknown" in result
        assert "Anonymous Work" in result

    def test_no_year(self, formatter: ReferenceFormatter) -> None:
        source = SourceRecord(
            title="No Date Work",
            authors=[Author(full_name="John Smith", family_name="Smith", given_name="John")],
            source_type=SourceType.JOURNAL_ARTICLE,
        )
        result = formatter.format_citation(source, CitationStyle.APA)
        assert "n.d." in result

    def test_many_authors(self, formatter: ReferenceFormatter) -> None:
        authors = [
            Author(full_name=f"Author {i}", family_name=f"Author{i}", given_name=f"A{i}")
            for i in range(25)
        ]
        source = SourceRecord(
            title="Many Authors Paper",
            authors=authors,
            year=2023,
            source_type=SourceType.JOURNAL_ARTICLE,
        )
        result = formatter.format_citation(source, CitationStyle.APA)
        assert "et al." in result

    def test_format_bibliography_empty(self, formatter: ReferenceFormatter) -> None:
        result = formatter.format_bibliography([], CitationStyle.APA)
        assert result == ""

    def test_format_bibliography_single(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_bibliography([book], CitationStyle.APA)
        assert "Doe" in result
        assert "Introduction to Deep Learning" in result

    def test_default_style(self, formatter: ReferenceFormatter, book: SourceRecord) -> None:
        result = formatter.format_citation(book)
        # Default should be APA
        assert "(2022)" in result


class TestJournalAbbreviation:
    """Tests for Vancouver journal abbreviation."""

    def test_abbreviate_common_journal(self) -> None:
        result = ReferenceFormatter._abbreviate_journal("Journal of the American Medical Association")
        assert "J" in result
        assert "Am" in result or "Amer" in result

    def test_abbreviate_short_name(self) -> None:
        result = ReferenceFormatter._abbreviate_journal("Nature")
        # Words > 4 chars get first 4 chars + period
        assert result == "Natu."

    def test_abbreviate_without_skip_words(self) -> None:
        result = ReferenceFormatter._abbreviate_journal("Physical Review Letters")
        assert "Phys" in result
        assert "Rev" in result
        assert "Lett" in result
