"""Tests for the paper outline generator."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID

import pytest

from academic_assistant.core.models import (
    ConfidenceLevel,
    LiteratureMap,
    LiteratureTheme,
    Outline,
    ResearchGap,
    ResearchQuestion,
    ResearchQuestionSet,
    Section,
)
from academic_assistant.writing.outline import OutlineGenerator, _count_section_words


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    return storage


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock()
    return llm


@pytest.fixture
def sample_literature_map() -> LiteratureMap:
    return LiteratureMap(
        topic="AI in Education",
        search_query="AI education",
        sources_considered=2,
        themes=[
            LiteratureTheme(
                name="Personalized Learning",
                description="AI enables adaptive learning paths for students",
                supporting_sources=[UUID("11111111-1111-1111-1111-111111111111")],
                salience=0.9,
            ),
        ],
        gaps=[
            ResearchGap(
                description="Few studies examine long-term effects of AI tutoring",
                related_themes=["Personalized Learning"],
                proposed_direction="Longitudinal study of AI tutoring outcomes",
            ),
        ],
        key_trends=["Rise of generative AI in education"],
    )


@pytest.fixture
def sample_question_set() -> ResearchQuestionSet:
    return ResearchQuestionSet(
        topic="AI in Education",
        questions=[
            ResearchQuestion(
                question="How does AI tutoring affect long-term student outcomes?",
                rationale="Current literature lacks longitudinal studies.",
                supporting_literature=[UUID("11111111-1111-1111-1111-111111111111")],
                novelty_assessment="Novel longitudinal perspective",
                feasibility=ConfidenceLevel.MEDIUM,
                hypothesis="AI tutoring improves retention over 12 months",
                methodology_suggestions=["Randomized controlled trial"],
            ),
        ],
    )


@pytest.fixture
def sample_outline() -> Outline:
    return Outline(
        title="AI in Education: A Study of Personalized Learning",
        abstract_goal=(
            "This paper investigates the long-term effects of "
            "AI tutoring on student outcomes."
        ),
        sections=[
            Section(
                title="Introduction",
                level=1,
                goal="Introduce the research problem and state contributions",
                evidence_needed=[
                    "Statistics on AI adoption in education",
                    "Gap in longitudinal studies",
                ],
                estimated_word_count=1000,
                subsections=[
                    Section(
                        title="Background",
                        level=2,
                        goal="Provide background context",
                        evidence_needed=["Historical overview of AI in education"],
                        estimated_word_count=500,
                    ),
                ],
            ),
            Section(
                title="Literature Review",
                level=1,
                goal="Review related work on AI tutoring systems",
                evidence_needed=["Personalized learning studies", "AI tutoring effectiveness"],
                estimated_word_count=2000,
            ),
            Section(
                title="Methodology",
                level=1,
                goal="Describe research methodology",
                evidence_needed=["RCT design references", "Measurement instruments"],
                estimated_word_count=1500,
            ),
            Section(
                title="Results",
                level=1,
                goal="Present findings from the study",
                evidence_needed=["Statistical analysis results"],
                estimated_word_count=2500,
            ),
            Section(
                title="Discussion",
                level=1,
                goal="Interpret results and discuss implications",
                evidence_needed=["Comparison with prior work"],
                estimated_word_count=1500,
            ),
            Section(
                title="Conclusion",
                level=1,
                goal="Summarize findings and suggest future work",
                evidence_needed=[],
                estimated_word_count=500,
            ),
        ],
        target_journal="Journal of Educational AI",
        total_estimated_words=9500,
    )


class TestOutlineGenerator:
    """Tests for OutlineGenerator."""

    def test_init(self, mock_storage: MagicMock) -> None:
        """Test initialisation creates a valid instance."""
        generator = OutlineGenerator(storage=mock_storage)
        assert generator.storage == mock_storage
        assert generator.llm is not None

    def test_generate_with_literature_map_and_questions(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_literature_map: LiteratureMap,
        sample_question_set: ResearchQuestionSet,
        sample_outline: Outline,
    ) -> None:
        """Test generate() with existing LiteratureMap and ResearchQuestionSet."""
        mock_llm.generate_structured.return_value = sample_outline

        generator = OutlineGenerator(storage=mock_storage, llm_client=mock_llm)

        result = generator.generate(
            project_id="test-project",
            literature_map=sample_literature_map,
            research_questions=sample_question_set,
            target_journal="Journal of Educational AI",
        )

        assert result.title == "AI in Education"
        assert len(result.sections) == 6
        assert result.target_journal == "Journal of Educational AI"
        assert result.total_estimated_words == 9500
        assert result.abstract_goal is not None

        # Verify artifact was saved
        mock_storage.save_artifact.assert_called_once_with(
            project_id="test-project",
            artifact_type="outline",
            data=result.model_dump(),
        )

    def test_generate_with_target_journal(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_literature_map: LiteratureMap,
        sample_question_set: ResearchQuestionSet,
        sample_outline: Outline,
    ) -> None:
        """Test generate() with a target journal specified."""
        mock_llm.generate_structured.return_value = sample_outline

        generator = OutlineGenerator(storage=mock_storage, llm_client=mock_llm)

        result = generator.generate(
            project_id="test-project",
            literature_map=sample_literature_map,
            research_questions=sample_question_set,
            target_journal="Nature Education",
        )

        assert result.target_journal == "Nature Education"

    def test_generate_loads_from_artifacts(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_literature_map: LiteratureMap,
        sample_question_set: ResearchQuestionSet,
        sample_outline: Outline,
    ) -> None:
        """Test generate() loads LiteratureMap and questions from artifacts."""
        mock_storage.list_artifacts.side_effect = [
            # First call: literature_map artifacts
            [
                {
                    "id": "art-1",
                    "type": "literature_map",
                    "data": sample_literature_map.model_dump(),
                    "created_at": "2024-01-01",
                }
            ],
            # Second call: research_questions artifacts
            [
                {
                    "id": "art-2",
                    "type": "research_questions",
                    "data": sample_question_set.model_dump(),
                    "created_at": "2024-01-01",
                }
            ],
        ]
        mock_llm.generate_structured.return_value = sample_outline

        generator = OutlineGenerator(storage=mock_storage, llm_client=mock_llm)

        result = generator.generate(project_id="test-project")

        assert result.title == "AI in Education"
        assert len(result.sections) == 6

        # Verify artifacts were loaded
        assert mock_storage.list_artifacts.call_count == 2

    def test_generate_runs_synthesis_when_no_artifacts(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
    ) -> None:
        """Test generate() runs new synthesis when no artifacts exist."""
        mock_storage.list_artifacts.return_value = []
        mock_storage.list_sources.return_value = []  # triggers ValueError in synthesizer

        generator = OutlineGenerator(storage=mock_storage, llm_client=mock_llm)

        with pytest.raises(ValueError, match="No sources found"):
            generator.generate(project_id="test-project")

    def test_format_themes(
        self,
        mock_storage: MagicMock,
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test _format_themes produces expected output."""
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_themes(sample_literature_map)

        assert "Personalized Learning" in formatted
        assert "Salience: 0.90" in formatted

    def test_format_themes_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_themes handles empty themes."""
        lit_map = LiteratureMap(topic="Test", search_query="")
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_themes(lit_map)
        assert formatted == "No themes identified."

    def test_format_gaps(
        self,
        mock_storage: MagicMock,
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test _format_gaps produces expected output."""
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_gaps(sample_literature_map)

        assert "long-term effects" in formatted
        assert "Longitudinal study" in formatted

    def test_format_gaps_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_gaps handles empty gaps."""
        lit_map = LiteratureMap(topic="Test", search_query="")
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_gaps(lit_map)
        assert formatted == "No research gaps identified."

    def test_format_trends(
        self,
        mock_storage: MagicMock,
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test _format_trends produces expected output."""
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_trends(sample_literature_map)

        assert "generative AI" in formatted

    def test_format_trends_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_trends handles empty trends."""
        lit_map = LiteratureMap(topic="Test", search_query="")
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_trends(lit_map)
        assert formatted == "No trends identified."

    def test_format_questions(
        self,
        mock_storage: MagicMock,
        sample_question_set: ResearchQuestionSet,
    ) -> None:
        """Test _format_questions produces expected output."""
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_questions(sample_question_set)

        assert "AI tutoring" in formatted
        assert "longitudinal" in formatted.lower()
        assert "medium" in formatted.lower()

    def test_format_questions_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_questions handles empty questions."""
        q_set = ResearchQuestionSet(topic="Test")
        generator = OutlineGenerator(storage=mock_storage)
        formatted = generator._format_questions(q_set)
        assert formatted == "No research questions provided."

    def test_calculate_total_words(self, sample_outline: Outline) -> None:
        """Test word count calculation."""
        total = OutlineGenerator._calculate_total_words(sample_outline)
        assert total == 9500  # sum of all section estimates

    def test_count_section_words_with_subsections(self) -> None:
        """Test recursive word count in sections with subsections."""
        section = Section(
            title="Test",
            level=1,
            goal="Test",
            estimated_word_count=1000,
            subsections=[
                Section(title="Sub A", level=2, goal="", estimated_word_count=500),
                Section(title="Sub B", level=2, goal="", estimated_word_count=300),
            ],
        )
        total = _count_section_words(section)
        assert total == 1800  # 1000 + 500 + 300
