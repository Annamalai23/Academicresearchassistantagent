"""Tests for the literature review synthesis pipeline."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest

from academic_assistant.core.models import (
    Author,
    ConfidenceLevel,
    LiteratureMap,
    LiteratureTheme,
    ResearchGap,
    SourceRecord,
    SourceType,
    TextChunk,
)
from academic_assistant.review.synthesizer import LiteratureReviewSynthesizer


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    return storage


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock()
    return llm


@pytest.fixture
def mock_vector_store() -> MagicMock:
    vs = MagicMock()
    return vs


@pytest.fixture
def sample_sources() -> list[SourceRecord]:
    return [
        SourceRecord(
            id=UUID("11111111-1111-1111-1111-111111111111"),
            title="Paper One: AI in Education",
            authors=[Author(full_name="Smith, J.")],
            year=2023,
            journal="Journal of AI",
            abstract="This paper explores AI applications in education.",
            keywords=["AI", "education"],
            source_type=SourceType.JOURNAL_ARTICLE,
        ),
        SourceRecord(
            id=UUID("22222222-2222-2222-2222-222222222222"),
            title="Paper Two: Machine Learning Methods",
            authors=[Author(full_name="Doe, A.")],
            year=2024,
            journal="ML Journal",
            abstract="A study of machine learning methods.",
            keywords=["ML", "methods"],
            source_type=SourceType.CONFERENCE_PAPER,
        ),
    ]


@pytest.fixture
def sample_chunks() -> list[TextChunk]:
    return [
        TextChunk(
            id=uuid4(),
            document_id=uuid4(),
            project_id=uuid4(),
            chunk_index=0,
            text="AI in education has shown promising results in recent years.",
            page_number=1,
            source_id=UUID("11111111-1111-1111-1111-111111111111"),
            embedding=[0.1, 0.2, 0.3],
        ),
        TextChunk(
            id=uuid4(),
            document_id=uuid4(),
            project_id=uuid4(),
            chunk_index=1,
            text="Machine learning methods continue to evolve rapidly.",
            page_number=2,
            source_id=UUID("22222222-2222-2222-2222-222222222222"),
            embedding=[0.4, 0.5, 0.6],
        ),
    ]


@pytest.fixture
def sample_literature_map() -> LiteratureMap:
    return LiteratureMap(
        topic="AI Research",
        search_query="AI in education machine learning",
        sources_considered=2,
        sources_included=[],
        themes=[
            LiteratureTheme(
                name="AI in Education",
                description="Application of AI technologies in educational contexts",
                supporting_sources=[UUID("11111111-1111-1111-1111-111111111111")],
                salience=0.8,
            ),
            LiteratureTheme(
                name="ML Methods",
                description="Advances in machine learning methodology",
                supporting_sources=[UUID("22222222-2222-2222-2222-222222222222")],
                salience=0.6,
            ),
        ],
        gaps=[
            ResearchGap(
                description="Limited research on AI in primary education",
                related_themes=["AI in Education"],
                supporting_sources=[UUID("11111111-1111-1111-1111-111111111111")],
                proposed_direction="Investigate AI applications in K-12 settings",
            ),
        ],
        key_trends=["Increased use of transformer models", "Focus on explainability"],
    )


class TestLiteratureReviewSynthesizer:
    """Tests for LiteratureReviewSynthesizer."""

    def test_init(self, mock_storage: MagicMock) -> None:
        """Test initialisation creates a valid instance."""
        synthesizer = LiteratureReviewSynthesizer(storage=mock_storage)
        assert synthesizer.storage == mock_storage
        assert synthesizer.llm is not None
        assert synthesizer.vector_store is not None

    def test_run_no_sources_raises_error(
        self, mock_storage: MagicMock, mock_llm: MagicMock
    ) -> None:
        """Test that run() raises ValueError when no sources exist."""
        mock_storage.list_sources.return_value = []
        synthesizer = LiteratureReviewSynthesizer(
            storage=mock_storage, llm_client=mock_llm
        )

        with pytest.raises(ValueError, match="No sources found in project"):
            synthesizer.run(project_id="test-project")

    def test_run_with_sources_and_chunks(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        mock_vector_store: MagicMock,
        sample_sources: list[SourceRecord],
        sample_chunks: list[TextChunk],
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test full pipeline with mocked dependencies."""
        mock_storage.list_sources.return_value = sample_sources
        mock_storage.get_all_project_chunks_with_embeddings.return_value = sample_chunks
        mock_vector_store.search_project_chunks.return_value = [
            (sample_chunks[0], 0.85),
            (sample_chunks[1], 0.72),
        ]
        mock_llm.generate_structured.return_value = sample_literature_map

        synthesizer = LiteratureReviewSynthesizer(
            storage=mock_storage,
            llm_client=mock_llm,
            vector_store=mock_vector_store,
        )

        result = synthesizer.run(
            project_id="test-project",
            topic="AI Research",
            top_k_chunks=10,
            evidence_per_theme=2,
        )

        # Verify the result
        assert result.topic == "AI Research"
        assert len(result.themes) == 2
        assert len(result.gaps) == 1
        assert len(result.key_trends) == 2
        assert result.sources_considered == 2
        assert len(result.sources_included) == 2

        # Verify evidence spans attached
        for theme in result.themes:
            assert len(theme.evidence_spans) > 0
            for evidence in theme.evidence_spans:
                assert isinstance(evidence.source_id, UUID)
                assert evidence.text

        # Verify artifact was saved
        mock_storage.save_artifact.assert_called_once()

    def test_run_vector_search_fallback(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        mock_vector_store: MagicMock,
        sample_sources: list[SourceRecord],
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test fallback when vector search raises an exception."""
        mock_storage.list_sources.return_value = sample_sources
        sample_chunks = [
            TextChunk(
                id=uuid4(),
                document_id=uuid4(),
                project_id=uuid4(),
                chunk_index=0,
                text="Some text content.",
                embedding=[0.1, 0.2, 0.3],
            )
        ]
        mock_storage.get_all_project_chunks_with_embeddings.return_value = sample_chunks
        mock_vector_store.search_project_chunks.side_effect = Exception(
            "API key not found"
        )
        mock_llm.generate_structured.return_value = sample_literature_map

        synthesizer = LiteratureReviewSynthesizer(
            storage=mock_storage,
            llm_client=mock_llm,
            vector_store=mock_vector_store,
        )

        # Should not raise — falls back to first chunks
        result = synthesizer.run(project_id="test-project", topic="AI Research")
        assert result.topic == "AI Research"

    def test_format_sources(
        self, mock_storage: MagicMock, sample_sources: list[SourceRecord]
    ) -> None:
        """Test _format_sources produces expected output."""
        synthesizer = LiteratureReviewSynthesizer(storage=mock_storage)
        formatted = synthesizer._format_sources(sample_sources)

        assert "Paper One: AI in Education" in formatted
        assert "Paper Two: Machine Learning Methods" in formatted
        assert str(sample_sources[0].id) in formatted
        assert str(sample_sources[1].id) in formatted

    def test_format_chunks(
        self,
        mock_storage: MagicMock,
        sample_chunks: list[TextChunk],
    ) -> None:
        """Test _format_chunks produces expected output."""
        synthesizer = LiteratureReviewSynthesizer(storage=mock_storage)
        chunk_tuples = [(sample_chunks[0], 0.85), (sample_chunks[1], 0.72)]
        formatted = synthesizer._format_chunks(chunk_tuples)

        assert "relevance: 0.850" in formatted
        assert "relevance: 0.720" in formatted
        assert "AI in education has shown" in formatted
        assert "Machine learning methods" in formatted

    def test_attach_evidence_spans(
        self,
        mock_storage: MagicMock,
        mock_vector_store: MagicMock,
        sample_sources: list[SourceRecord],
        sample_chunks: list[TextChunk],
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test evidence span attachment with vector search."""
        mock_vector_store.search_project_chunks.return_value = [
            (sample_chunks[0], 0.92),
            (sample_chunks[1], 0.68),
        ]

        synthesizer = LiteratureReviewSynthesizer(
            storage=mock_storage, vector_store=mock_vector_store
        )

        result = synthesizer._attach_evidence_spans(
            literature_map=sample_literature_map,
            sources=sample_sources,
            chunks_with_emb=sample_chunks,
            evidence_per_theme=2,
            query="AI research",
        )

        for theme in result.themes:
            assert len(theme.evidence_spans) > 0
            # Check confidence mapping
            high_conf = [e for e in theme.evidence_spans if e.confidence == ConfidenceLevel.HIGH]
            med_conf = [e for e in theme.evidence_spans if e.confidence == ConfidenceLevel.MEDIUM]
            assert len(high_conf) > 0
            assert len(med_conf) > 0

    def test_attach_evidence_spans_empty_chunks(
        self,
        mock_storage: MagicMock,
        sample_sources: list[SourceRecord],
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test evidence linking returns map unchanged when no chunks."""
        synthesizer = LiteratureReviewSynthesizer(storage=mock_storage)
        result = synthesizer._attach_evidence_spans(
            literature_map=sample_literature_map,
            sources=sample_sources,
            chunks_with_emb=[],
            evidence_per_theme=2,
            query="AI",
        )

        # All themes should have empty evidence spans
        for theme in result.themes:
            assert len(theme.evidence_spans) == 0

    def test_attach_evidence_spans_vector_search_failure(
        self,
        mock_storage: MagicMock,
        mock_vector_store: MagicMock,
        sample_sources: list[SourceRecord],
        sample_chunks: list[TextChunk],
        sample_literature_map: LiteratureMap,
    ) -> None:
        """Test evidence linking handles vector search failure gracefully."""
        mock_vector_store.search_project_chunks.side_effect = Exception("Search failed")

        synthesizer = LiteratureReviewSynthesizer(
            storage=mock_storage, vector_store=mock_vector_store
        )

        result = synthesizer._attach_evidence_spans(
            literature_map=sample_literature_map,
            sources=sample_sources,
            chunks_with_emb=sample_chunks,
            evidence_per_theme=2,
            query="AI",
        )

        # Should return map unchanged when vector search fails
        for theme in result.themes:
            assert len(theme.evidence_spans) == 0
