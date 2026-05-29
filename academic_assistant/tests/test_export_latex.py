"""Tests for the LaTeX export module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from academic_assistant.core.models import (
    Author,
    CitationStyle,
    Outline,
    Section,
    SourceRecord,
    SourceType,
)
from academic_assistant.export.latex import LatexExporter


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    return storage


@pytest.fixture
def sample_sources() -> list[SourceRecord]:
    return [
        SourceRecord(
            title="Deep Learning in Education",
            authors=[Author(full_name="John Smith", family_name="Smith", given_name="John")],
            year=2023,
            journal="Journal of Educational AI",
            volume="15",
            issue="3",
            pages="100-120",
            doi="10.1234/edu.2023.001",
            source_type=SourceType.JOURNAL_ARTICLE,
        ),
        SourceRecord(
            title="AI for Personalized Learning",
            authors=[
                Author(full_name="Jane Doe", family_name="Doe", given_name="Jane"),
                Author(full_name="Bob Wilson", family_name="Wilson", given_name="Bob"),
            ],
            year=2022,
            journal="Learning Technology Review",
            volume="8",
            issue="2",
            pages="50-75",
            doi="10.1234/ai.2022.002",
            source_type=SourceType.JOURNAL_ARTICLE,
        ),
    ]


@pytest.fixture
def sample_outline() -> Outline:
    return Outline(
        title="Deep Learning Applications in Education: A Systematic Review",
        abstract_goal="This paper reviews the current state of deep learning applications in education.",
        sections=[
            Section(
                title="Introduction",
                level=1,
                goal="Introduce the topic and state the research questions.",
                evidence_needed=["@smith2023", "@doe2022"],
                estimated_word_count=1000,
                subsections=[
                    Section(
                        title="Background",
                        level=2,
                        goal="Provide background context.",
                        estimated_word_count=500,
                    ),
                ],
            ),
            Section(
                title="Methodology",
                level=1,
                goal="Describe the systematic review methodology.",
                estimated_word_count=1500,
            ),
        ],
        total_estimated_words=6500,
    )


class TestLatexExporter:
    """Tests for LatexExporter."""

    def test_init(self, mock_storage: MagicMock) -> None:
        exporter = LatexExporter(storage=mock_storage)
        assert exporter.storage == mock_storage
        assert exporter.formatter is not None

    def test_generate_basic(
        self,
        mock_storage: MagicMock,
        sample_outline: Outline,
        sample_sources: list[SourceRecord],
        tmp_path: Path,
    ) -> None:
        project = MagicMock()
        project.id = str(uuid4())
        project.name = "Test Project"
        project.target_journal = "Test Journal"

        mock_storage.get_project.return_value = project
        mock_storage.list_sources.return_value = sample_sources
        mock_storage.list_artifacts.side_effect = [
            [{"data": sample_outline.model_dump()}],  # outline
            [],  # style_profile (empty)
        ]

        exporter = LatexExporter(storage=mock_storage)
        output_dir = exporter.generate(
            project_id=str(project.id),
            output_dir=str(tmp_path / "latex_export"),
            author_name="Test Author",
            citation_style=CitationStyle.APA,
        )

        # Check that files were created
        assert (output_dir / "main.tex").exists()
        assert (output_dir / "references.bib").exists()
        assert (output_dir / "Makefile").exists()
        assert (output_dir / "README.md").exists()

        # Check main.tex content
        tex_content = (output_dir / "main.tex").read_text()
        assert "Deep Learning Applications in Education" in tex_content
        assert "Test Author" in tex_content
        assert "Introduction" in tex_content
        assert "Methodology" in tex_content
        assert "references.bib" in tex_content

        # Check .bib content
        bib_content = (output_dir / "references.bib").read_text()
        assert "@article" in bib_content
        assert "smith2023" in bib_content
        assert "doe2022" in bib_content
        assert "10.1234/edu.2023.001" in bib_content

    def test_generate_with_style_profile(
        self,
        mock_storage: MagicMock,
        sample_outline: Outline,
        sample_sources: list[SourceRecord],
        tmp_path: Path,
    ) -> None:
        project = MagicMock()
        project.id = str(uuid4())
        project.name = "Style Test"
        project.target_journal = None

        mock_storage.get_project.return_value = project
        mock_storage.list_sources.return_value = sample_sources
        mock_storage.list_artifacts.side_effect = [
            [{"data": sample_outline.model_dump()}],
            [{"data": {"average_sentence_length": 25.5, "voice_notes": "Formal academic"}}],
        ]

        exporter = LatexExporter(storage=mock_storage)
        output_dir = exporter.generate(
            project_id=str(project.id),
            output_dir=str(tmp_path / "style_export"),
            citation_style=CitationStyle.IEEE,
        )

        assert (output_dir / "main.tex").exists()
        tex_content = (output_dir / "main.tex").read_text()
        assert "Style Test" in tex_content

    def test_generate_no_outline(
        self,
        mock_storage: MagicMock,
        sample_sources: list[SourceRecord],
        tmp_path: Path,
    ) -> None:
        project = MagicMock()
        project.id = str(uuid4())
        project.name = "No Outline Project"
        project.target_journal = None

        mock_storage.get_project.return_value = project
        mock_storage.list_sources.return_value = sample_sources
        mock_storage.list_artifacts.return_value = []  # No artifacts

        exporter = LatexExporter(storage=mock_storage)
        output_dir = exporter.generate(
            project_id=str(project.id),
            output_dir=str(tmp_path / "no_outline"),
        )

        assert (output_dir / "main.tex").exists()
        tex_content = (output_dir / "main.tex").read_text()
        assert "Abstract text" in tex_content

    def test_generate_project_not_found(
        self, mock_storage: MagicMock
    ) -> None:
        mock_storage.get_project.return_value = None

        exporter = LatexExporter(storage=mock_storage)

        with pytest.raises(ValueError, match="not found"):
            exporter.generate(project_id="nonexistent")

    def test_bibtex_key_generation(self) -> None:
        source = SourceRecord(
            title="Test",
            authors=[Author(full_name="John Smith", family_name="Smith", given_name="John")],
            year=2023,
        )
        key = LatexExporter._bibtex_key(source, 0)
        assert key == "smith2023"

    def test_bibtex_key_no_author(self) -> None:
        source = SourceRecord(
            title="Test",
            authors=[],
            year=2023,
        )
        key = LatexExporter._bibtex_key(source, 0)
        assert "unknown" in key

    def test_bibtex_key_null_family_name(self) -> None:
        source = SourceRecord(
            title="Test",
            authors=[Author(full_name="Some Institution")],
            year=2023,
        )
        key = LatexExporter._bibtex_key(source, 0)
        assert "unknown" in key

    def test_source_to_bibtex_article(self) -> None:
        source = SourceRecord(
            title="Test Article",
            authors=[Author(full_name="John Smith", family_name="Smith", given_name="John")],
            year=2023,
            journal="Test Journal",
            volume="10",
            issue="2",
            pages="1-10",
            doi="10.1234/test",
            source_type=SourceType.JOURNAL_ARTICLE,
        )
        bib = LatexExporter._source_to_bibtex("smith2023", source)
        assert "@article{smith2023" in bib
        assert "John Smith" in bib or "Smith, John" in bib
        assert "Test Article" in bib
        assert "10.1234/test" in bib

    def test_source_to_bibtex_book(self) -> None:
        source = SourceRecord(
            title="Test Book",
            authors=[Author(full_name="Jane Doe", family_name="Doe", given_name="Jane")],
            year=2022,
            publisher="Academic Press",
            isbn="978-0-123-45678-9",
            source_type=SourceType.BOOK,
        )
        bib = LatexExporter._source_to_bibtex("doe2022", source)
        assert "@book{doe2022" in bib
        assert "Test Book" in bib
        assert "Academic Press" in bib

    def test_makefile_generation(self, tmp_path: Path) -> None:
        LatexExporter._generate_makefile(tmp_path)
        makefile = tmp_path / "Makefile"
        assert makefile.exists()
        content = makefile.read_text()
        assert "latexmk" in content
        assert "main.tex" in content

    def test_readme_generation(self, tmp_path: Path) -> None:
        LatexExporter._generate_readme(tmp_path, "Test Project")
        readme = tmp_path / "README.md"
        assert readme.exists()
        content = readme.read_text()
        assert "Test Project" in content
        assert "latexmk" in content


class TestReferenceFormatter:
    """Tests for the reference formatter used by export."""

    def test_bibtex_key_from_source_ref(self) -> None:
        result = LatexExporter._source_ref("@smith2023")
        assert result == "smith2023"

    def test_citation_detection_bibtex(self) -> None:
        assert LatexExporter._is_citation("@smith2023")
        assert not LatexExporter._is_citation("Some regular text")
