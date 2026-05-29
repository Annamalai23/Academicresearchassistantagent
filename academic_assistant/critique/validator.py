"""Citation and claim validation for academic documents.

Provides tools to verify that citations resolve to known sources
and that claims made in a document are supported by the project's
evidence base.
"""

from __future__ import annotations

import re
from typing import Optional

from academic_assistant.core.config import load_config
from academic_assistant.core.models import (
    CitationVerification,
    ClaimVerification,
    ConfidenceLevel,
    SourceRecord,
    TextChunk,
    ValidationReport,
)
from academic_assistant.core.storage import StorageManager
from academic_assistant.retrieval.vector_store import VectorStore

CITATION_KEY_PATTERN = re.compile(r"@[a-zA-Z0-9_:\-./]+")
PAREN_CITATION_PATTERN = re.compile(r"\([^)]*\d{4}[^)]*\)")
BRACKET_CITATION_PATTERN = re.compile(r"\[[0-9,\s\-]+\]")


class CitationValidator:
    """Verify citations in a document against project sources.

    Extracts citation markers from document text and checks whether
    they resolve to existing SourceRecords in the project.
    """

    def __init__(self, storage: StorageManager) -> None:
        self.storage = storage

    def check_citations(
        self,
        project_id: str,
        document_id: Optional[str] = None,
        text_content: Optional[str] = None,
    ) -> ValidationReport:
        """Check citations in a document against the project's sources.

        Args:
            project_id: The project UUID string.
            document_id: Optional specific document UUID. If provided,
                loads text from storage.
            text_content: Optional raw text to analyze. Provide either
                this or document_id.

        Returns:
            A ValidationReport with citation checks.
        """
        text = text_content
        if text is None and document_id is not None:
            text = self._get_document_text(document_id)

        if text is None:
            raise ValueError(
                "No text content provided. Pass text_content or document_id."
            )

        sources = self.storage.list_sources(project_id)
        source_map = self._build_source_map(sources)

        citation_keys = self._extract_citation_keys(text)
        paren_citations = self._extract_paren_citations(text)

        verifications: list[CitationVerification] = []
        missing_keys: list[str] = []
        unresolved_keys: list[str] = []

        for key in citation_keys:
            cleaned = key.lstrip("@")
            resolved = cleaned in source_map
            verification = CitationVerification(
                citation_key=key,
                resolved=resolved,
                doi=source_map[cleaned].doi if resolved else None,
                confidence=ConfidenceLevel.HIGH if resolved else ConfidenceLevel.UNVERIFIED,
                error=None if resolved else f"Citation key '{key}' not found in project sources",
            )
            verifications.append(verification)
            if not resolved:
                missing_keys.append(key)

        for citation in paren_citations:
            verification = CitationVerification(
                citation_key=citation,
                resolved=False,
                confidence=ConfidenceLevel.UNVERIFIED,
                error="Parenthetical citation (requires manual verification)",
            )
            verifications.append(verification)
            unresolved_keys.append(citation)

        return ValidationReport(
            citations_checked=verifications,
            missing_citations=missing_keys,
            unresolved_citation_keys=unresolved_keys,
        )

    def _get_document_text(self, document_id: str) -> Optional[str]:
        """Retrieve full text content from storage."""
        from sqlalchemy import text

        with self.storage.engine.connect() as conn:
            result = conn.execute(
                text("SELECT text_content FROM documents WHERE id = :id"),
                {"id": document_id},
            ).fetchone()
            return result[0] if result else None

    @staticmethod
    def _build_source_map(
        sources: list[SourceRecord],
    ) -> dict[str, SourceRecord]:
        """Build a lookup map from BibTeX key or DOI to SourceRecord."""
        source_map: dict[str, SourceRecord] = {}
        for source in sources:
            if source.doi:
                source_map[source.doi.lower()] = source
            if source.arxiv_id:
                source_map[source.arxiv_id] = source
        return source_map

    @staticmethod
    def _extract_citation_keys(text: str) -> list[str]:
        """Extract BibTeX-style citation keys like @author2023."""
        keys = CITATION_KEY_PATTERN.findall(text)
        cleaned = [k.rstrip(".,;:!?") for k in keys]
        return list(set(cleaned))

    @staticmethod
    def _extract_paren_citations(text: str) -> list[str]:
        """Extract parenthetical citations like (Author, 2023)."""
        return list(set(PAREN_CITATION_PATTERN.findall(text)))

    @staticmethod
    def _extract_bracket_citations(text: str) -> list[str]:
        """Extract bracket citations like [1] or [1, 2]."""
        return list(set(BRACKET_CITATION_PATTERN.findall(text)))


class ClaimValidator:
    """Validate claims in a document against the project's evidence base.

    Uses vector search to find supporting or contradicting evidence
    for claims extracted from the document.
    """

    def __init__(
        self,
        storage: StorageManager,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self.storage = storage
        cfg = load_config()
        self.vector_store = vector_store or VectorStore(cfg)

    def validate_claims(
        self,
        project_id: str,
        document_id: Optional[str] = None,
        text_content: Optional[str] = None,
        max_claims: int = 10,
    ) -> ValidationReport:
        """Validate claims in a document against project evidence.

        Args:
            project_id: The project UUID string.
            document_id: Optional specific document UUID.
            text_content: Optional raw text to analyze.
            max_claims: Maximum number of claims to validate.

        Returns:
            A ValidationReport with claim verifications.
        """
        text = text_content
        if text is None and document_id is not None:
            text = self._get_document_text(document_id)

        if text is None:
            raise ValueError(
                "No text content provided. Pass text_content or document_id."
            )

        chunks = self.storage.get_all_project_chunks_with_embeddings(project_id)
        if not chunks:
            raise ValueError(
                "No chunks with embeddings found in project. "
                "Ingest documents with embedding generation first."
            )

        claims = self._extract_claims(text, max_claims)

        verifications: list[ClaimVerification] = []
        for claim in claims:
            verification = self._verify_claim(claim, chunks)
            verifications.append(verification)

        unsupported = [
            v.claim for v in verifications
            if not v.supported
        ]

        return ValidationReport(
            claims_checked=verifications,
            unsupported_claims=unsupported,
        )

    def _get_document_text(self, document_id: str) -> Optional[str]:
        """Retrieve full text content from storage."""
        from sqlalchemy import text

        with self.storage.engine.connect() as conn:
            result = conn.execute(
                text("SELECT text_content FROM documents WHERE id = :id"),
                {"id": document_id},
            ).fetchone()
            return result[0] if result else None

    @staticmethod
    def _extract_claims(text: str, max_claims: int = 10) -> list[str]:
        """Extract claim-like sentences from text.

        Claims are sentences that make assertive statements:
        - Contain words like "shows", "demonstrates", "proves", "indicates"
        - Or are complex declarative sentences (> 15 words with specific markers)
        """
        sentences = re.split(r"(?<=[.!?])\s+", text)
        claim_markers = {
            "shows", "demonstrates", "proves", "indicates", "reveals",
            "suggests", "implies", "confirms", "establishes", "finds",
            "found", "observed", "identified", "concluded", "determined",
            "significant", "substantial", "critical", "essential",
            "we argue", "we propose", "we hypothesize", "our results",
            "our analysis", "these findings", "this study",
        }

        claims: list[str] = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue

            lower = sentence.lower()
            if any(marker in lower for marker in claim_markers):
                claims.append(sentence)
                if len(claims) >= max_claims:
                    break

        return claims

    def _verify_claim(
        self,
        claim: str,
        chunks: list[TextChunk],
    ) -> ClaimVerification:
        """Verify a single claim against evidence chunks."""
        try:
            results = self.vector_store.search_project_chunks(
                query=claim,
                chunks=chunks,
                top_k=3,
            )
        except Exception:
            return ClaimVerification(
                claim=claim,
                supported=False,
                confidence=ConfidenceLevel.UNVERIFIED,
                notes="Vector search unavailable",
            )

        if not results:
            return ClaimVerification(
                claim=claim,
                supported=False,
                confidence=ConfidenceLevel.LOW,
                notes="No supporting evidence found in project sources",
            )

        best_chunk, best_score = results[0]
        supported = best_score > 0.5

        if best_score > 0.7:
            confidence = ConfidenceLevel.HIGH
        elif best_score > 0.5:
            confidence = ConfidenceLevel.MEDIUM
        else:
            confidence = ConfidenceLevel.LOW

        return ClaimVerification(
            claim=claim,
            source_id=best_chunk.source_id or best_chunk.document_id,
            supported=supported,
            supporting_evidence=best_chunk.text[:500],
            confidence=confidence,
            notes=f"Best evidence score: {best_score:.3f}",
        )
