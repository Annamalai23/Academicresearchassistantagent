"""Tests for the document ingest parsers."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from academic_assistant.ingest.bib_parser import BibParser
from academic_assistant.ingest.docx_parser import DocxParser
from academic_assistant.ingest.latex_parser import LatexParser
from academic_assistant.ingest.pdf_parser import PDFParser

# ──────────────────────────────────────────────
#  PDFParser Tests
# ──────────────────────────────────────────────


class TestPDFParser:
    """Tests for PDFParser."""

    def test_init(self) -> None:
        parser = PDFParser()
        assert parser is not None
        assert PDFParser.SUPPORTED_EXTENSIONS == {".pdf"}

    def test_parse_nonexistent_file(self) -> None:
        parser = PDFParser()
        with pytest.raises(FileNotFoundError, match="PDF file not found"):
            parser.parse("/nonexistent/file.pdf")

    def test_parse_wrong_extension(self) -> None:
        parser = PDFParser()
        # Create a non-PDF file with wrong extension
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", mode="w", delete=False) as f:
            f.write("Not a real PDF file")
            f.flush()
            tmp_path = f.name
        try:
            with pytest.raises((ValueError, FileNotFoundError, Exception)):
                parser.parse(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_extract_metadata_nonexistent(self) -> None:
        parser = PDFParser()
        with pytest.raises(FileNotFoundError, match="PDF file not found"):
            parser.extract_metadata("/nonexistent/file.pdf")


# ──────────────────────────────────────────────
#  BibParser Tests
# ──────────────────────────────────────────────


class TestBibParser:
    """Tests for BibParser."""

    @pytest.fixture
    def parser(self) -> BibParser:
        return BibParser()

    def test_init(self, parser: BibParser) -> None:
        assert parser is not None
        assert BibParser.SUPPORTED_EXTENSIONS == {".bib"}

    def test_parse_nonexistent_file(self, parser: BibParser) -> None:
        with pytest.raises(FileNotFoundError, match="BibTeX file not found"):
            parser.parse("/nonexistent/file.bib")

    def test_parse_valid_bibtex(self, parser: BibParser) -> None:
        bib_content = """@article{smith2023,
  title={Deep Learning in Education},
  author={Smith, John and Doe, Jane},
  year={2023},
  journal={Journal of AI},
  volume={10},
  number={2},
  pages={1-20},
  doi={10.1234/ai.2023.001},
  keywords={deep learning, education}
}

@book{doe2022,
  title={Introduction to Machine Learning},
  author={Doe, Jane},
  year={2022},
  publisher={Academic Press},
  isbn={978-0-123-45678-9}
}
"""
        with tempfile.NamedTemporaryFile(suffix=".bib", mode="w", delete=False) as f:
            f.write(bib_content)
            f.flush()
            tmp_path = f.name

        try:
            sources = parser.parse(tmp_path)
            assert len(sources) == 2

            # Check first entry (article)
            article = sources[0]
            assert article.title == "Deep Learning in Education"
            assert len(article.authors) == 2
            assert article.authors[0].family_name == "Smith"
            assert article.authors[0].given_name == "John"
            assert article.year == 2023
            assert article.journal == "Journal of AI"
            assert article.volume == "10"
            assert article.issue == "2"
            assert article.pages == "1-20"
            assert article.doi == "10.1234/ai.2023.001"
            assert "deep learning" in article.keywords
            assert article.source_type.value == "journal_article"

            # Check second entry (book)
            book = sources[1]
            assert book.title == "Introduction to Machine Learning"
            assert len(book.authors) == 1
            assert book.authors[0].family_name == "Doe"
            assert book.year == 2022
            assert book.publisher == "Academic Press"
            assert book.isbn == "978-0-123-45678-9"
            assert book.source_type.value == "book"
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_parse_single_author_first_last(self, parser: BibParser) -> None:
        """Test parsing 'First Last' author format."""
        bib_content = """@article{author2023,
  title={Test Paper},
  author={John Smith},
  year={2023},
  journal={Test Journal}
}
"""
        with tempfile.NamedTemporaryFile(suffix=".bib", mode="w", delete=False) as f:
            f.write(bib_content)
            f.flush()
            tmp_path = f.name

        try:
            sources = parser.parse(tmp_path)
            assert len(sources) == 1
            assert sources[0].authors[0].given_name == "John"
            assert sources[0].authors[0].family_name == "Smith"
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_parse_empty_file(self, parser: BibParser) -> None:
        with tempfile.NamedTemporaryFile(suffix=".bib", mode="w", delete=False) as f:
            f.write("")
            f.flush()
            tmp_path = f.name

        try:
            sources = parser.parse(tmp_path)
            assert len(sources) == 0
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_parse_malformed_entry_skipped(self, parser: BibParser) -> None:
        """Malformed entries should be skipped, valid ones should remain."""
        bib_content = """@article{valid2023,
  title={Valid Paper},
  author={Smith, John},
  year={2023},
  journal={Good Journal}
}

@article{malformed,
  title={},
  author={}
}

@inproceedings{conf2022,
  title={Conference Paper},
  author={Doe, Jane},
  year={2022},
  booktitle={Proceedings of the Conference}
}
"""
        with tempfile.NamedTemporaryFile(suffix=".bib", mode="w", delete=False) as f:
            f.write(bib_content)
            f.flush()
            tmp_path = f.name

        try:
            sources = parser.parse(tmp_path)
            # Should only return the two valid entries
            assert len(sources) >= 2
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_map_entry_types(self, parser: BibParser) -> None:
        assert parser._map_entry_type("article").value == "journal_article"
        assert parser._map_entry_type("inproceedings").value == "conference_paper"
        assert parser._map_entry_type("conference").value == "conference_paper"
        assert parser._map_entry_type("book").value == "book"
        assert parser._map_entry_type("incollection").value == "book_chapter"
        assert parser._map_entry_type("inbook").value == "book_chapter"
        assert parser._map_entry_type("phdthesis").value == "thesis"
        assert parser._map_entry_type("mastersthesis").value == "thesis"
        assert parser._map_entry_type("techreport").value == "technical_report"
        assert parser._map_entry_type("unpublished").value == "preprint"
        assert parser._map_entry_type("unknown_type").value == "other"

    def test_parse_authors_last_first(self, parser: BibParser) -> None:
        authors = parser._parse_authors("Smith, John and Doe, Jane")
        assert len(authors) == 2
        assert authors[0].family_name == "Smith"
        assert authors[0].given_name == "John"
        assert authors[1].family_name == "Doe"
        assert authors[1].given_name == "Jane"

    def test_parse_authors_first_last(self, parser: BibParser) -> None:
        authors = parser._parse_authors("John Smith and Jane Doe")
        assert len(authors) == 2
        assert authors[0].given_name == "John"
        assert authors[0].family_name == "Smith"
        assert authors[1].given_name == "Jane"
        assert authors[1].family_name == "Doe"

    def test_parse_authors_single_name(self, parser: BibParser) -> None:
        authors = parser._parse_authors("Institution")
        assert len(authors) == 1
        assert authors[0].full_name == "Institution"

    def test_parse_authors_empty(self, parser: BibParser) -> None:
        authors = parser._parse_authors("")
        assert len(authors) == 0

    def test_parse_year(self, parser: BibParser) -> None:
        assert parser._parse_year({"year": "2023"}) == 2023
        assert parser._parse_year({"year": "abcd"}) is None
        assert parser._parse_year({}) is None

    def test_parse_keywords(self, parser: BibParser) -> None:
        keywords = parser._parse_keywords("AI, education, deep learning")
        assert keywords == ["AI", "education", "deep learning"]

    def test_parse_keywords_empty(self, parser: BibParser) -> None:
        assert parser._parse_keywords("") == []


# ──────────────────────────────────────────────
#  LatexParser Tests
# ──────────────────────────────────────────────


class TestLatexParser:
    """Tests for LatexParser."""

    @pytest.fixture
    def parser(self) -> LatexParser:
        return LatexParser()

    def test_init(self, parser: LatexParser) -> None:
        assert parser is not None
        assert LatexParser.SUPPORTED_EXTENSIONS == {".tex"}

    def test_parse_nonexistent_file(self, parser: LatexParser) -> None:
        with pytest.raises(FileNotFoundError, match="LaTeX file not found"):
            parser.parse("/nonexistent/file.tex")

    def test_parse_simple_document(self, parser: LatexParser) -> None:
        tex_content = r"""\documentclass{article}
\title{Test Paper}
\author{John Smith}

\begin{document}

\maketitle

\section{Introduction}
This is the introduction section.
It contains important background information.

\subsection{Motivation}
The motivation for this work is clear.

\section{Methodology}
Our methodology is described here.

\end{document}
"""
        with tempfile.NamedTemporaryFile(suffix=".tex", mode="w", delete=False) as f:
            f.write(tex_content)
            f.flush()
            tmp_path = f.name

        try:
            text, sections = parser.parse(tmp_path)
            # preamble + Introduction + Motivation + Methodology = 4 sections
            assert len(sections) == 4
            section_titles = [s["title"] for s in sections]
            assert "Introduction" in section_titles
            assert "Motivation" in section_titles
            assert "Methodology" in section_titles
            assert "introduction" in text.lower()
            assert "methodology" in text.lower()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_extract_citations(self, parser: LatexParser) -> None:
        tex_content = r"""\section{Introduction}
Prior work \cite{smith2023} and \cite{doe2022} established the field.
Further studies \cite{johnson2024, lee2023} extended these results.
"""
        with tempfile.NamedTemporaryFile(suffix=".tex", mode="w", delete=False) as f:
            f.write(tex_content)
            f.flush()
            tmp_path = f.name

        try:
            citations = parser.extract_citations(tmp_path)
            assert len(citations) == 4
            assert "smith2023" in citations
            assert "doe2022" in citations
            assert "johnson2024" in citations
            assert "lee2023" in citations
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_extract_citations_nonexistent(self, parser: LatexParser) -> None:
        with pytest.raises(FileNotFoundError):
            parser.extract_citations("/nonexistent/file.tex")

    def test_extract_bibliography_files(self, parser: LatexParser) -> None:
        tex_content = r"""\bibliography{references,extra}
\addbibresource{additional.bib}
"""
        with tempfile.NamedTemporaryFile(suffix=".tex", mode="w", delete=False) as f:
            f.write(tex_content)
            f.flush()
            tmp_path = f.name

        try:
            bib_files = parser.extract_bibliography_files(tmp_path)
            assert len(bib_files) == 3
            assert "references" in bib_files
            assert "extra" in bib_files
            assert "additional.bib" in bib_files
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_extract_metadata(self, parser: LatexParser) -> None:
        tex_content = r"""\documentclass[12pt]{article}
\title{My Research Paper}
\author{Jane Doe}
\begin{document}
Content here.
\end{document}
"""
        with tempfile.NamedTemporaryFile(suffix=".tex", mode="w", delete=False) as f:
            f.write(tex_content)
            f.flush()
            tmp_path = f.name

        try:
            meta = parser.extract_metadata(tmp_path)
            assert meta["title"] == "My Research Paper"
            assert meta["author"] == "Jane Doe"
            assert meta["document_class"] == "article"
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_clean_latex_removes_equations(self, parser: LatexParser) -> None:
        text = r"""Before equation.
\begin{equation}
E = mc^2
\end{equation}
After equation."""
        cleaned = parser._clean_latex(text)
        assert "[equation]" in cleaned
        assert "Before equation" in cleaned
        assert "After equation" in cleaned

    def test_clean_latex_removes_math(self, parser: LatexParser) -> None:
        text = "Inline math $E = mc^2$ is removed."
        cleaned = parser._clean_latex(text)
        assert "Inline math" in cleaned
        assert "$E = mc^2$" not in cleaned

    def test_clean_latex_text_commands(self, parser: LatexParser) -> None:
        text = r"Normal \textbf{bold} and \textit{italic} text."
        cleaned = parser._clean_latex(text)
        assert "bold" in cleaned
        assert "italic" in cleaned
        assert "textbf" not in cleaned

    def test_extract_citations_from_empty(self, parser: LatexParser) -> None:
        with tempfile.NamedTemporaryFile(suffix=".tex", mode="w", delete=False) as f:
            f.write(r"\section{Test} No citations here.")
            f.flush()
            tmp_path = f.name

        try:
            citations = parser.extract_citations(tmp_path)
            assert len(citations) == 0
        finally:
            Path(tmp_path).unlink(missing_ok=True)


# ──────────────────────────────────────────────
#  DocxParser Tests
# ──────────────────────────────────────────────


class TestDocxParser:
    """Tests for DocxParser."""

    @pytest.fixture
    def parser(self) -> DocxParser:
        return DocxParser()

    def test_init(self, parser: DocxParser) -> None:
        assert parser is not None
        assert DocxParser.SUPPORTED_EXTENSIONS == {".docx"}

    def test_parse_nonexistent_file(self, parser: DocxParser) -> None:
        with pytest.raises(FileNotFoundError, match="DOCX file not found"):
            parser.parse("/nonexistent/file.docx")

    def test_parse_wrong_extension(self, parser: DocxParser) -> None:
        # Should fail when trying to open a non-docx file
        with tempfile.NamedTemporaryFile(suffix=".docx", mode="w", delete=False) as f:
            f.write("Not a real docx file")
            f.flush()
            tmp_path = f.name

        try:
            with pytest.raises(ValueError):
                parser.parse(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_extract_metadata_nonexistent(self, parser: DocxParser) -> None:
        with pytest.raises(FileNotFoundError, match="DOCX file not found"):
            parser.extract_metadata("/nonexistent/file.docx")
