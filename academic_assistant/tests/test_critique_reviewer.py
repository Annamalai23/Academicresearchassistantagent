"""Tests for the peer review simulator."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from academic_assistant.core.models import (
    DocumentRecord,
    PeerReviewSet,
    ReviewComment,
    ReviewerReport,
    ReviewRole,
)
from academic_assistant.critique.reviewer import PeerReviewSimulator


@pytest.fixture
def mock_storage() -> MagicMock:
    storage = MagicMock()
    return storage


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock()
    return llm


@pytest.fixture
def sample_document() -> DocumentRecord:
    return DocumentRecord(
        id=uuid4(),
        project_id=uuid4(),
        filename="paper_draft.txt",
        file_type="txt",
        title="My Research Paper Draft",
        word_count=500,
    )


@pytest.fixture
def sample_reviewer_report() -> ReviewerReport:
    return ReviewerReport(
        reviewer_role=ReviewRole.SUPPORTIVE,
        reviewer_name="Supportive Reviewer",
        strengths=[
            "Clear research question and well-motivated study",
            "Strong methodological approach",
        ],
        weaknesses=[
            "Limited sample size may affect generalizability",
        ],
        blocking_concerns=[],
        detailed_comments=[
            ReviewComment(
                section="Introduction",
                comment="The introduction provides good context.",
                severity="minor",
                category="structure",
            ),
        ],
        revision_priorities=[
            "Expand the sample size discussion",
        ],
        overall_assessment="A promising study with some limitations to address.",
    )


class TestPeerReviewSimulator:
    """Tests for PeerReviewSimulator."""

    def test_init(self, mock_storage: MagicMock) -> None:
        simulator = PeerReviewSimulator(storage=mock_storage)
        assert simulator.storage == mock_storage
        assert simulator.llm is not None

    def test_review_draft_all_roles(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_document: DocumentRecord,
        sample_reviewer_report: ReviewerReport,
    ) -> None:
        mock_storage.list_documents.return_value = [sample_document]

        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (
            "This is a sample research paper. It discusses an important topic "
            "in the field. Our results show significant findings. The methodology "
            "follows established protocols. We conclude that further research is needed."
        )
        mock_conn.execute.return_value = mock_result
        mock_storage.engine.connect.return_value.__enter__.return_value = mock_conn

        mock_llm.generate_structured.return_value = sample_reviewer_report

        simulator = PeerReviewSimulator(storage=mock_storage, llm_client=mock_llm)
        result = simulator.review_draft(project_id="test-project")

        assert isinstance(result, PeerReviewSet)
        assert result.paper_title == "My Research Paper Draft"
        assert len(result.reviews) == 5  # all roles
        assert mock_llm.generate_structured.call_count == 5

        mock_storage.save_artifact.assert_called_once()

    def test_review_draft_specific_role(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_document: DocumentRecord,
        sample_reviewer_report: ReviewerReport,
    ) -> None:
        mock_storage.list_documents.return_value = [sample_document]

        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (
            "This paper examines the impact of machine learning on education. "
            "Our findings demonstrate significant improvements in student outcomes."
        )
        mock_conn.execute.return_value = mock_result
        mock_storage.engine.connect.return_value.__enter__.return_value = mock_conn

        mock_llm.generate_structured.return_value = sample_reviewer_report

        simulator = PeerReviewSimulator(storage=mock_storage, llm_client=mock_llm)
        result = simulator.review_draft(
            project_id="test-project",
            roles=[ReviewRole.DEVILS_ADVOCATE],
        )

        assert len(result.reviews) == 1
        assert result.reviews[0].reviewer_role == ReviewRole.DEVILS_ADVOCATE
        assert mock_llm.generate_structured.call_count == 1

    def test_review_draft_specific_document(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_document: DocumentRecord,
        sample_reviewer_report: ReviewerReport,
    ) -> None:
        mock_storage.list_documents.return_value = [sample_document]

        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (
            "This is a paper about quantum computing applications."
        )
        mock_conn.execute.return_value = mock_result
        mock_storage.engine.connect.return_value.__enter__.return_value = mock_conn

        mock_llm.generate_structured.return_value = sample_reviewer_report

        simulator = PeerReviewSimulator(storage=mock_storage, llm_client=mock_llm)
        result = simulator.review_draft(
            project_id="test-project",
            document_id=str(sample_document.id),
        )

        assert isinstance(result, PeerReviewSet)
        assert len(result.reviews) == 5

    def test_review_draft_no_documents_raises_error(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
    ) -> None:
        mock_storage.list_documents.return_value = []

        simulator = PeerReviewSimulator(storage=mock_storage, llm_client=mock_llm)

        with pytest.raises(ValueError, match="No documents found"):
            simulator.review_draft(project_id="test-project")

    def test_review_draft_no_text_content_raises_error(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_document: DocumentRecord,
    ) -> None:
        mock_storage.list_documents.return_value = [sample_document]

        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (None,)
        mock_conn.execute.return_value = mock_result
        mock_storage.engine.connect.return_value.__enter__.return_value = mock_conn

        simulator = PeerReviewSimulator(storage=mock_storage, llm_client=mock_llm)

        with pytest.raises(ValueError, match="no text content"):
            simulator.review_draft(project_id="test-project")

    def test_review_draft_nonexistent_document_id(
        self,
        mock_storage: MagicMock,
        mock_llm: MagicMock,
        sample_document: DocumentRecord,
    ) -> None:
        mock_storage.list_documents.return_value = [sample_document]

        simulator = PeerReviewSimulator(storage=mock_storage, llm_client=mock_llm)

        with pytest.raises(ValueError, match="not found in project"):
            simulator.review_draft(
                project_id="test-project",
                document_id="nonexistent-id",
            )
