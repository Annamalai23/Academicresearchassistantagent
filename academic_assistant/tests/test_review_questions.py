"""Tests for the research question generation."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID

import pytest

from academic_assistant.core.models import (
    ConfidenceLevel,
    LiteratureMap,
    LiteratureTheme,
    ResearchGap,
    ResearchQuestion,
    ResearchQuestionSet,
)
from academic_assistant.review.questions import ResearchQuestionGenerator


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
            LiteratureTheme(
                name="Assessment Automation",
                description="AI-driven grading and feedback systems",
                supporting_sources=[UUID("22222222-2222-2222-2222-222222222222")],
                salience=0.7,
            ),
        ],
        gaps=[
            ResearchGap(
                description="Few studies examine long-term effects of AI tutoring",
                related_themes=["Personalized Learning"],
                proposed_direction="Longitudinal study of AI tutoring outcomes",
            ),
        ],
        key_trends=["Rise of generative AI in education", "Focus on equity and access"],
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
                methodology_suggestions=["Randomized controlled trial", "Mixed methods"],
            ),
        ],
    )


class TestResearchQuestionGenerator:
    """Tests for ResearchQuestionGenerator."""

    def test_init(self, mock_storage: MagicMock) -> None:
        """Test initialisation creates a valid instance."""
        generator = ResearchQuestionGenerator(storage=mock_storage)
        assert generator.storage == mock_storage
        assert generator.llm is not None

    def test_suggest_with_literature_map(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_literature_map: LiteratureMap,
        sample_question_set: ResearchQuestionSet,
    ) -> None:
        """Test suggest() with an existing LiteratureMap."""
        mock_llm.generate_structured.return_value = sample_question_set

        generator = ResearchQuestionGenerator(
            storage=mock_storage, llm_client=mock_llm
        )

        result = generator.suggest(
            project_id="test-project",
            literature_map=sample_literature_map,
            num_questions=3,
        )

        assert result.topic == "AI in Education"
        assert len(result.questions) == 1
        assert "AI tutoring" in result.questions[0].question
        assert result.questions[0].feasibility == ConfidenceLevel.MEDIUM

        # Verify artifact was saved
        mock_storage.save_artifact.assert_called_once_with(
            project_id="test-project",
            artifact_type="research_questions",
            data=result.model_dump(),
        )

    def test_suggest_loads_from_artifact(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_literature_map: LiteratureMap,
        sample_question_set: ResearchQuestionSet,
    ) -> None:
        """Test suggest() loads LiteratureMap from artifact when not provided."""
        mock_storage.list_artifacts.return_value = [
            {
                "id": "art-1",
                "type": "literature_map",
                "data": sample_literature_map.model_dump(),
                "created_at": "2024-01-01",
            }
        ]
        mock_llm.generate_structured.return_value = sample_question_set

        generator = ResearchQuestionGenerator(
            storage=mock_storage, llm_client=mock_llm
        )

        result = generator.suggest(project_id="test-project", num_questions=3)

        assert result.topic == "AI in Education"
        mock_storage.list_artifacts.assert_called_once_with(
            project_id="test-project", artifact_type="literature_map"
        )

    def test_suggest_runs_synthesis_when_no_artifact(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_question_set: ResearchQuestionSet,
    ) -> None:
        """Test suggest() runs a new synthesis when no literature map exists."""
        mock_storage.list_artifacts.return_value = []
        mock_storage.list_sources.return_value = []  # triggers ValueError in synthesizer
        mock_llm.generate_structured.return_value = sample_question_set

        generator = ResearchQuestionGenerator(
            storage=mock_storage, llm_client=mock_llm
        )

        # The synthesizer's run() will raise ValueError since
        # list_sources returns empty
        with pytest.raises(ValueError, match="No sources found"):
            generator.suggest(project_id="test-project", num_questions=3)

    def test_format_themes(
        self,
        mock_storage: MagicMock,
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test _format_themes produces expected output."""
        generator = ResearchQuestionGenerator(storage=mock_storage)
        formatted = generator._format_themes(sample_literature_map)

        assert "Personalized Learning" in formatted
        assert "Assessment Automation" in formatted
        assert "Salience: 0.90" in formatted
        assert "11111111" in formatted

    def test_format_themes_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_themes handles empty themes."""
        lit_map = LiteratureMap(topic="Test", search_query="")
        generator = ResearchQuestionGenerator(storage=mock_storage)
        formatted = generator._format_themes(lit_map)
        assert formatted == "No themes identified."

    def test_format_gaps(
        self,
        mock_storage: MagicMock,
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test _format_gaps produces expected output."""
        generator = ResearchQuestionGenerator(storage=mock_storage)
        formatted = generator._format_gaps(sample_literature_map)

        assert "long-term effects" in formatted
        assert "Personalized Learning" in formatted
        assert "Longitudinal study" in formatted

    def test_format_gaps_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_gaps handles empty gaps."""
        lit_map = LiteratureMap(topic="Test", search_query="")
        generator = ResearchQuestionGenerator(storage=mock_storage)
        formatted = generator._format_gaps(lit_map)
        assert formatted == "No research gaps identified."

    def test_format_trends(
        self,
        mock_storage: MagicMock,
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test _format_trends produces expected output."""
        generator = ResearchQuestionGenerator(storage=mock_storage)
        formatted = generator._format_trends(sample_literature_map)

        assert "generative AI" in formatted
        assert "equity and access" in formatted

    def test_format_trends_empty(self, mock_storage: MagicMock) -> None:
        """Test _format_trends handles empty trends."""
        lit_map = LiteratureMap(topic="Test", search_query="")
        generator = ResearchQuestionGenerator(storage=mock_storage)
        formatted = generator._format_trends(lit_map)
        assert formatted == "No trends identified."
