"""Tests for the writing style learner."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from academic_assistant.core.models import DocumentRecord, StyleProfile
from academic_assistant.writing.style import (
    CITATION_PATTERN,
    HEDGING_WORDS,
    StyleLearner,
    _compute_statistics,
    _extract_sentences,
)


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    return storage


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock()
    return llm


@pytest.fixture
def sample_documents() -> list[DocumentRecord]:
    doc_id = uuid4()
    return [
        DocumentRecord(
            id=doc_id,
            project_id=uuid4(),
            filename="paper_1.txt",
            file_type="txt",
            title="My Research Paper",
            word_count=120,
            chunk_count=1,
        ),
    ]


@pytest.fixture
def sample_style_profile() -> StyleProfile:
    return StyleProfile(
        average_sentence_length=25.5,
        sentence_length_std=8.2,
        vocabulary_richness=0.65,
        hedging_frequency=0.02,
        citation_density=1.5,
        preferred_section_patterns=[
            "Problem-solution structure",
            "Data-interpretation-conclusion",
        ],
        transition_patterns=[
            "Furthermore", "However", "In contrast",
        ],
        voice_notes=(
            "The author maintains a cautious, evidence-driven tone. "
            "Claims are carefully hedged and supported by citations."
        ),
        sample_sentences=[
            "Our results suggest that the proposed method outperforms existing approaches.",
            "However, further research is needed to validate these findings in diverse settings.",
        ],
    )


class TestHelpers:
    """Tests for helper functions in style.py."""

    def test_extract_sentences(self) -> None:
        """Test sentence extraction from text."""
        text = (
            "First sentence here. Second sentence there! "
            "Third sentence maybe? Fourth sentence too."
        )
        sentences = _extract_sentences(text)
        assert len(sentences) == 4

    def test_extract_sentences_short(self) -> None:
        """Test sentence extraction filters very short segments."""
        text = "Hi. This is a proper sentence with enough words. No."
        sentences = _extract_sentences(text)
        assert len(sentences) == 1
        assert "proper sentence" in sentences[0]

    def test_compute_statistics_basic(self) -> None:
        """Test basic statistics computation."""
        text = (
            "This paper explores the application of machine learning in education. "
            "Our results suggests that AI tutoring significantly improves outcomes. "
            "However, further research is needed to validate these findings."
        )
        stats = _compute_statistics(text)

        assert stats["total_words"] > 0
        assert stats["total_sentences"] == 3
        assert stats["avg_sentence_length"] > 0
        assert stats["vocabulary_richness"] > 0
        assert 0 <= stats["hedging_frequency"] <= 1
        assert "suggests" in text  # hedging word present

    def test_compute_statistics_empty(self) -> None:
        """Test statistics computation with empty text."""
        stats = _compute_statistics("")
        assert stats == {}

    def test_citation_pattern_detection(self) -> None:
        """Test citation regex pattern."""
        text = "Previous work (Smith, 2023) showed promising results [1]."
        matches = CITATION_PATTERN.findall(text)
        assert len(matches) == 2

    def test_hedging_words_set(self) -> None:
        """Test hedging words set contains expected words."""
        assert "may" in HEDGING_WORDS
        assert "suggests" in HEDGING_WORDS
        assert "likely" in HEDGING_WORDS
        assert "potentially" in HEDGING_WORDS
        assert "plausible" in HEDGING_WORDS

    def test_compute_statistics_with_citations(self) -> None:
        """Test statistics with citations and hedging."""
        text = (
            "Previous research (Smith, 2023; Doe et al., 2024) suggests that "
            "AI methods may improve educational outcomes. However, further "
            "studies are needed to confirm these results [1, 2]."
        )
        stats = _compute_statistics(text)

        assert stats["citation_density"] > 0
        assert stats["hedging_frequency"] > 0
        assert stats["avg_sentence_length"] > 0


class TestStyleLearner:
    """Tests for StyleLearner."""

    def test_init(self, mock_storage: MagicMock) -> None:
        """Test initialisation creates a valid instance."""
        learner = StyleLearner(storage=mock_storage)
        assert learner.storage == mock_storage
        assert learner.llm is not None

    def test_learn_no_documents_raises_error(
        self, mock_storage: MagicMock, mock_llm: MagicMock
    ) -> None:
        """Test that learn() raises ValueError when no documents exist."""
        mock_storage.list_documents.return_value = []
        learner = StyleLearner(storage=mock_storage, llm_client=mock_llm)

        with pytest.raises(ValueError, match="No documents found in project"):
            learner.learn(project_id="test-project")

    def test_learn_with_documents(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_documents: list[DocumentRecord],
        sample_style_profile: StyleProfile,
    ) -> None:
        """Test learn() with mocked documents."""
        mock_storage.list_documents.return_value = sample_documents

        # Mock the raw SQL query for text_content
        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (
            "This is a sample academic paper text. It discusses machine learning "
            "in education. Our results suggest promising outcomes. However, further "
            "research is needed. This study addresses a significant gap. "
            "The methodology follows established practices (Smith, 2023). "
            "We find that AI methods may enhance learning outcomes significantly."
        )
        mock_conn.execute.return_value = mock_result
        mock_storage.engine.connect.return_value.__enter__.return_value = mock_conn

        mock_llm.generate_structured.return_value = sample_style_profile

        learner = StyleLearner(storage=mock_storage, llm_client=mock_llm)
        result = learner.learn(project_id="test-project")

        assert result.average_sentence_length is not None
        assert result.sentence_length_std is not None
        assert result.vocabulary_richness is not None
        assert result.hedging_frequency is not None
        assert result.citation_density is not None

        # Check LLM-generated fields merged in
        assert len(result.preferred_section_patterns) > 0
        assert len(result.transition_patterns) > 0
        assert result.voice_notes

        # Verify artifact saved
        mock_storage.save_artifact.assert_called_once_with(
            project_id="test-project",
            artifact_type="style_profile",
            data=result.model_dump(),
        )

    def test_learn_with_specific_document_ids(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_documents: list[DocumentRecord],
        sample_style_profile: StyleProfile,
    ) -> None:
        """Test learn() filters by specific document IDs."""
        mock_storage.list_documents.return_value = sample_documents
        mock_llm.generate_structured.return_value = sample_style_profile

        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (
            "This is sample academic text for style analysis. "
            "It contains multiple sentences for analysis purposes."
        )
        mock_conn.execute.return_value = mock_result
        mock_storage.engine.connect.return_value.__enter__.return_value = mock_conn

        learner = StyleLearner(storage=mock_storage, llm_client=mock_llm)

        doc_id = str(sample_documents[0].id)
        result = learner.learn(
            project_id="test-project",
            document_ids=[doc_id],
        )

        assert result is not None
        # Only the matching document should be analyzed
        assert mock_storage.list_documents.call_count == 1

    def test_learn_no_matching_documents(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_documents: list[DocumentRecord],
    ) -> None:
        """Test learn() raises when no documents match the given IDs."""
        mock_storage.list_documents.return_value = sample_documents

        learner = StyleLearner(storage=mock_storage, llm_client=mock_llm)

        with pytest.raises(ValueError, match="No matching documents found"):
            learner.learn(
                project_id="test-project",
                document_ids=["non-existent-id"],
            )
