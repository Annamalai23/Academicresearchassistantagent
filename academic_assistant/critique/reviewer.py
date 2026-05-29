"""Multi-perspective peer review simulation.

Generates structured peer review reports from multiple reviewer personas
(supportive, methods-focused, writing-focused, devil's advocate) by
analyzing a document's text content via LLM.
"""

from __future__ import annotations

from typing import Optional

from academic_assistant.core.llm import LLMClient
from academic_assistant.core.models import (
    DocumentRecord,
    PeerReviewSet,
    ReviewerReport,
    ReviewRole,
)
from academic_assistant.core.storage import StorageManager

REVIEW_ROLE_DISPLAY_NAMES: dict[ReviewRole, str] = {
    ReviewRole.SUPPORTIVE: "Supportive Reviewer",
    ReviewRole.METHODS: "Methods Reviewer",
    ReviewRole.WRITING: "Writing & Clarity Reviewer",
    ReviewRole.DEVILS_ADVOCATE: "Devil's Advocate",
    ReviewRole.GENERAL: "General Reviewer",
}

REVIEW_ROLE_INSTRUCTIONS: dict[ReviewRole, str] = {
    ReviewRole.SUPPORTIVE: (
        "You are a **supportive and constructive** reviewer. "
        "You focus on highlighting the paper's strengths and potential. "
        "When you identify weaknesses, frame them as opportunities for "
        "improvement with actionable suggestions. Be encouraging but honest."
    ),
    ReviewRole.METHODS: (
        "You are a **methods and methodology** expert reviewer. "
        "You scrutinize the research design, sample size, statistical methods, "
        "validity threats, reproducibility, and ethical considerations. "
        "You are precise, technical, and demand methodological rigor."
    ),
    ReviewRole.WRITING: (
        "You are a **writing and clarity** reviewer. "
        "You focus on the paper's structure, flow, argument coherence, "
        "paragraph transitions, conciseness, jargon usage, and overall readability. "
        "You care about whether the narrative is compelling and accessible."
    ),
    ReviewRole.DEVILS_ADVOCATE: (
        "You are a **devil's advocate** reviewer. "
        "Your job is to stress-test every claim, assumption, and conclusion. "
        "You look for alternative explanations, overlooked confounds, "
        "overstated claims, confirmation bias, and logical fallacies. "
        "You are skeptical but fair — your goal is to strengthen the paper "
        "by finding its weakest points."
    ),
    ReviewRole.GENERAL: (
        "You are an **experienced journal reviewer** with broad expertise. "
        "You assess the paper holistically: significance, novelty, methodology, "
        "presentation, and contribution to the field. Provide balanced, "
        "constructive feedback that would help an editor make a decision."
    ),
}


REVIEW_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert academic peer reviewer. {role_instruction}

Your task is to review the provided document and produce a structured review report.

## Output Requirements
Return a `ReviewerReport` with the following sections:
1. **Reviewer name** — A persona-appropriate name reflecting your role
2. **Strengths** — 2-4 specific strengths of the work
3. **Weaknesses** — 2-4 specific weaknesses or areas for improvement
4. **Blocking concerns** — Issues that must be addressed before publication (0-3)
5. **Detailed comments** — Section-by-section feedback as `ReviewComment` objects, each with:
   - The section/part of the text being commented on
   - The comment text
   - Severity (minor, major, blocking)
   - Category (clarity, evidence, methods, structure, general)
   - An optional suggested fix
6. **Revision priorities** — 3-5 ordered action items for the authors
7. **Overall assessment** — 2-3 sentence summary of your evaluation

Be specific, reference the text directly, and provide actionable feedback.
"""

REVIEW_USER_PROMPT_TEMPLATE = """\
Please review the following academic document.

## Document Title
{document_title}

## Document Text
{document_text}

## Instructions
- Read the entire document carefully
- Provide specific, actionable feedback based on your reviewer role
- Reference specific passages where applicable
- Be constructive and professional
"""


class PeerReviewSimulator:
    """Simulate multi-perspective peer review of an academic document.

    Takes a document from the project and generates structured review
    reports from multiple reviewer personas.
    """

    def __init__(
        self,
        storage: StorageManager,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.storage = storage
        self.llm = llm_client or LLMClient()

    def review_draft(
        self,
        project_id: str,
        document_id: Optional[str] = None,
        roles: Optional[list[ReviewRole]] = None,
    ) -> PeerReviewSet:
        """Run a multi-perspective peer review on a project document.

        Args:
            project_id: The project UUID string.
            document_id: Optional specific document UUID to review.
                If None, uses the most recently added document.
            roles: List of ReviewRole personas to simulate.
                If None, all five roles are used.

        Returns:
            A PeerReviewSet with one ReviewerReport per role.
        """
        document = self._resolve_document(project_id, document_id)
        doc_text = self._get_document_text(str(document.id))
        if not doc_text:
            raise ValueError(
                f"Document '{document.id}' has no text content. "
                "Re-ingest the document with text extraction."
            )

        if roles is None:
            roles = [
                ReviewRole.SUPPORTIVE,
                ReviewRole.METHODS,
                ReviewRole.WRITING,
                ReviewRole.DEVILS_ADVOCATE,
                ReviewRole.GENERAL,
            ]

        reports: list[ReviewerReport] = []
        for role in roles:
            report = self._generate_review(
                document_title=document.title or document.filename,
                document_text=doc_text,
                role=role,
            )
            reports.append(report)

        peer_review = PeerReviewSet(
            paper_title=document.title or document.filename,
            reviews=reports,
        )

        self.storage.save_artifact(
            project_id=project_id,
            artifact_type="peer_review",
            data=peer_review.model_dump(),
        )

        return peer_review

    def _resolve_document(
        self, project_id: str, document_id: Optional[str] = None
    ) -> DocumentRecord:
        """Resolve which document to review."""
        documents = self.storage.list_documents(project_id)
        if not documents:
            raise ValueError(
                "No documents found in project. "
                "Ingest papers first via 'acad ingest'."
            )

        if document_id:
            matching = [d for d in documents if str(d.id) == document_id]
            if not matching:
                raise ValueError(f"Document '{document_id}' not found in project.")
            return matching[0]

        return documents[0]

    def _get_document_text(self, document_id: str) -> Optional[str]:
        """Retrieve full text content of a document."""
        from sqlalchemy import text

        with self.storage.engine.connect() as conn:
            result = conn.execute(
                text("SELECT text_content FROM documents WHERE id = :id"),
                {"id": document_id},
            ).fetchone()
            return result[0] if result else None

    def _generate_review(
        self,
        document_title: str,
        document_text: str,
        role: ReviewRole,
    ) -> ReviewerReport:
        """Generate a review from a single reviewer persona."""
        display_name = REVIEW_ROLE_DISPLAY_NAMES.get(role, "Reviewer")
        role_instruction = REVIEW_ROLE_INSTRUCTIONS.get(
            role,
            "You are an experienced academic peer reviewer.",
        )

        system_prompt = REVIEW_SYSTEM_PROMPT_TEMPLATE.format(
            role_instruction=role_instruction,
        )
        user_prompt = REVIEW_USER_PROMPT_TEMPLATE.format(
            document_title=document_title,
            document_text=document_text[:8000],
        )

        report = self.llm.generate_structured(
            response_model=ReviewerReport,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        report.reviewer_role = role
        report.reviewer_name = display_name

        return report
