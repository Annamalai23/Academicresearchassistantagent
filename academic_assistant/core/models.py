"""Core Pydantic models for the Academic Research Assistant.

These models define the structured artifacts that flow through all workflows.
Every LLM-generated output is constrained to produce one of these types.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    """Types of academic sources."""

    JOURNAL_ARTICLE = "journal_article"
    CONFERENCE_PAPER = "conference_paper"
    BOOK = "book"
    BOOK_CHAPTER = "book_chapter"
    THESIS = "thesis"
    PREPRINT = "preprint"
    TECHNICAL_REPORT = "technical_report"
    WORKING_PAPER = "working_paper"
    OTHER = "other"


class CitationStyle(str, Enum):
    APA = "apa"
    CHICAGO = "chicago"
    MLA = "mla"
    IEEE = "ieee"
    VANCOUVER = "vancouver"


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNVERIFIED = "unverified"


class ReviewRole(str, Enum):
    SUPPORTIVE = "supportive"
    METHODS = "methods"  # focus on methodology
    WRITING = "writing"  # focus on clarity, style, structure
    DEVILS_ADVOCATE = "devils_advocate"
    GENERAL = "general"


# ──────────────────────────────────────────────
#  Source / Reference Models
# ──────────────────────────────────────────────


class Author(BaseModel):
    given_name: Optional[str] = None
    family_name: Optional[str] = None
    full_name: str
    affiliation: Optional[str] = None
    orcid: Optional[str] = None


class SourceRecord(BaseModel):
    """A canonical record for a scholarly source.

    This is the fundamental unit for all literature references.
    """

    id: UUID = Field(default_factory=uuid4)
    source_type: SourceType = SourceType.OTHER
    title: str
    authors: list[Author] = Field(default_factory=list)
    year: Optional[int] = None
    journal: Optional[str] = None
    volume: Optional[str] = None
    issue: Optional[str] = None
    pages: Optional[str] = None
    doi: Optional[str] = None
    isbn: Optional[str] = None
    issn: Optional[str] = None
    arxiv_id: Optional[str] = None
    pmid: Optional[str] = None
    publisher: Optional[str] = None
    url: Optional[str] = None
    abstract: Optional[str] = None
    keywords: list[str] = Field(default_factory=list)
    citation_count: Optional[int] = None

    # Local metadata
    confidence: ConfidenceLevel = ConfidenceLevel.UNVERIFIED
    local_path: Optional[str] = None  # path to local PDF copy if available
    notes: str = ""
    tags: list[str] = Field(default_factory=list)
    date_added: datetime = Field(default_factory=datetime.now)
    date_updated: datetime = Field(default_factory=datetime.now)

    def formatted_citation(self, style: CitationStyle = CitationStyle.APA) -> str:
        """Placeholder: format citation in the requested style."""
        # TODO: implement proper CSL-JSON formatting
        authors_str = "; ".join(a.full_name for a in self.authors)
        return f"{authors_str} ({self.year}). {self.title}. {self.journal or ''}."


class EvidenceSpan(BaseModel):
    """A specific span of evidence extracted from a source."""

    source_id: UUID
    source_title: str
    page_number: Optional[int] = None
    chunk_index: Optional[int] = None
    text: str
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


# ──────────────────────────────────────────────
#  Literature Review Models
# ──────────────────────────────────────────────


class LiteratureTheme(BaseModel):
    """A theme identified in the literature."""

    name: str
    description: str
    supporting_sources: list[UUID] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    salience: float = Field(default=0.5, ge=0.0, le=1.0)


class ResearchGap(BaseModel):
    """A gap or open question identified in the literature."""

    description: str
    related_themes: list[str] = Field(default_factory=list)
    supporting_sources: list[UUID] = Field(default_factory=list)
    proposed_direction: Optional[str] = None


class LiteratureMap(BaseModel):
    """Output of a literature review."""

    topic: str
    search_query: str
    sources_considered: int = 0
    sources_included: list[SourceRecord] = Field(default_factory=list)
    themes: list[LiteratureTheme] = Field(default_factory=list)
    gaps: list[ResearchGap] = Field(default_factory=list)
    key_trends: list[str] = Field(default_factory=list)
    date_generated: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Research Question Models
# ──────────────────────────────────────────────


class ResearchQuestion(BaseModel):
    """A candidate research question or hypothesis."""

    question: str
    rationale: str
    supporting_literature: list[UUID] = Field(default_factory=list)
    novelty_assessment: str = ""
    feasibility: ConfidenceLevel = ConfidenceLevel.MEDIUM
    hypothesis: Optional[str] = None
    methodology_suggestions: list[str] = Field(default_factory=list)


class ResearchQuestionSet(BaseModel):
    """A set of generated research questions."""

    topic: str
    questions: list[ResearchQuestion] = Field(default_factory=list)
    date_generated: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Outline Models
# ──────────────────────────────────────────────


class Section(BaseModel):
    """A section or subsection of a paper outline."""

    title: str
    level: int = 1  # 1 = top-level section, 2 = subsection, etc.
    goal: str = ""  # what this section should accomplish
    evidence_needed: list[str] = Field(default_factory=list)
    subsections: list[Section] = Field(default_factory=list)
    estimated_word_count: Optional[int] = None


class Outline(BaseModel):
    """Complete paper outline."""

    title: str
    abstract_goal: str = ""
    sections: list[Section] = Field(default_factory=list)
    target_journal: Optional[str] = None
    total_estimated_words: Optional[int] = None
    date_generated: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Style Profile
# ──────────────────────────────────────────────


class StyleProfile(BaseModel):
    """Profile of a researcher's writing style based on past papers."""

    average_sentence_length: Optional[float] = None
    sentence_length_std: Optional[float] = None
    vocabulary_richness: Optional[float] = None  # type-token ratio
    preferred_section_patterns: list[str] = Field(default_factory=list)
    hedging_frequency: Optional[float] = None  # e.g. may, could, suggests
    citation_density: Optional[float] = None  # citations per sentence
    transition_patterns: list[str] = Field(default_factory=list)
    voice_notes: str = ""
    sample_sentences: list[str] = Field(default_factory=list)
    date_created: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Peer Review Models
# ──────────────────────────────────────────────


class ReviewComment(BaseModel):
    """A single review comment."""

    section: str = ""
    comment: str
    severity: str = "minor"  # minor, major, blocking
    category: str = "general"  # clarity, evidence, methods, structure, etc.
    suggested_fix: Optional[str] = None


class ReviewerReport(BaseModel):
    """Output from one reviewer persona."""

    reviewer_role: ReviewRole
    reviewer_name: str = ""
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    blocking_concerns: list[str] = Field(default_factory=list)
    detailed_comments: list[ReviewComment] = Field(default_factory=list)
    revision_priorities: list[str] = Field(default_factory=list)
    overall_assessment: str = ""


class PeerReviewSet(BaseModel):
    """Complete peer review simulation."""

    paper_title: str
    reviews: list[ReviewerReport] = Field(default_factory=list)
    date_generated: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Validation Models
# ──────────────────────────────────────────────


class CitationVerification(BaseModel):
    """Result of verifying a single citation."""

    citation_key: str
    resolved: bool = False
    doi: Optional[str] = None
    confidence: ConfidenceLevel = ConfidenceLevel.UNVERIFIED
    error: Optional[str] = None


class ClaimVerification(BaseModel):
    """Result of verifying a claim against evidence."""

    claim: str
    source_id: Optional[UUID] = None
    supported: bool = False
    supporting_evidence: Optional[str] = None
    confidence: ConfidenceLevel = ConfidenceLevel.UNVERIFIED
    notes: str = ""


class ValidationReport(BaseModel):
    """Aggregate validation results."""

    citations_checked: list[CitationVerification] = Field(default_factory=list)
    claims_checked: list[ClaimVerification] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    unresolved_citation_keys: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    date_generated: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Project & Storage Models
# ──────────────────────────────────────────────


class ProjectMetadata(BaseModel):
    """Metadata for a research project."""

    id: UUID = Field(default_factory=uuid4)
    name: str
    description: str = ""
    target_journal: Optional[str] = None
    citation_style: CitationStyle = CitationStyle.APA
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    source_count: int = 0
    document_count: int = 0
    current_outline: Optional[UUID] = None  # outline_id


class DocumentRecord(BaseModel):
    """Record of an uploaded/ingested document."""

    id: UUID = Field(default_factory=uuid4)
    project_id: UUID
    filename: str
    file_type: str  # pdf, docx, tex, md, bib
    title: Optional[str] = None
    source_id: Optional[UUID] = None  # linked SourceRecord if applicable
    word_count: Optional[int] = None
    chunk_count: Optional[int] = None
    date_added: datetime = Field(default_factory=datetime.now)


# ──────────────────────────────────────────────
#  Configuration Models
# ──────────────────────────────────────────────


class ExportFormat(str, Enum):
    """Supported export output formats."""
    LATEX = "latex"
    PDF = "pdf"


class TextChunk(BaseModel):
    """A chunk of text extracted from a document, with optional embedding."""

    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    project_id: UUID
    chunk_index: int
    text: str
    page_number: Optional[int] = None
    source_id: Optional[UUID] = None
    embedding: Optional[list[float]] = None


class SearchResult(BaseModel):
    """A unified search result from an academic source API."""

    source_api: str  # openalex, crossref, semantic_scholar
    title: str
    authors: list[Author] = Field(default_factory=list)
    year: Optional[int] = None
    journal: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    abstract: Optional[str] = None
    citation_count: Optional[int] = None
    relevance_score: Optional[float] = None
    source_type: SourceType = SourceType.OTHER
    raw_data: dict[str, Any] = Field(default_factory=dict)

    def to_source_record(self) -> SourceRecord:
        """Convert this search result to a canonical SourceRecord."""
        return SourceRecord(
            title=self.title,
            authors=self.authors,
            year=self.year,
            journal=self.journal,
            doi=self.doi,
            url=self.url,
            abstract=self.abstract,
            citation_count=self.citation_count,
            source_type=self.source_type,
            tags=[self.source_api],
        )


class LLMProviderConfig(BaseModel):
    """Configuration for an LLM provider."""

    provider: str = "openai"  # openai, anthropic, google, etc.
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 4096
    timeout_seconds: int = 60


class DeterministicConfig(BaseModel):
    """Configuration for deterministic behavior across the system.

    Enables reproducible outputs by seeding random number generators
    and controlling temperature/randomness in LLM calls.
    """

    seed: Optional[int] = Field(
        default=None,
        description="Global seed for deterministic random operations. Set to a fixed value for reproducibility.",
    )
    llm_temperature: Optional[float] = Field(
        default=None,
        description="Fixed temperature for LLM calls. Lower = more deterministic. Set to 0 for maximum determinism.",
        ge=0.0,
        le=2.0,
    )
    use_fixed_seed_for_embeddings: bool = Field(
        default=False,
        description="Use a fixed seed for embedding generation to ensure deterministic chunk ordering.",
    )
    deterministic_chunking: bool = Field(
        default=True,
        description="Use deterministic text chunking (no randomness in splits).",
    )
    reproducible_search: bool = Field(
        default=False,
        description="Ensure search results are reproducible (sort deterministically).",
    )




class PIIConfig(BaseModel):
    """Configuration for PII detection and redaction."""

    enabled: bool = Field(
        default=True,
        description="Enable PII detection and redaction globally.",
    )
    redact_strategy: str = Field(
        default="mask",
        description="Redaction strategy: 'mask', 'hash', or 'remove'.",
    )
    redact_in_logs: bool = Field(
        default=True,
        description="Redact PII in log output.",
    )
    redact_in_exports: bool = Field(
        default=True,
        description="Redact PII in exported documents.",
    )




class SecurityConfig(BaseModel):
    """Configuration for security hardening."""

    enable_path_sanitization: bool = Field(
        default=True,
        description="Enable path traversal attack prevention.",
    )
    enable_injection_detection: bool = Field(
        default=True,
        description="Enable command injection detection.",
    )
    max_upload_size_mb: int = Field(
        default=100,
        description="Maximum allowed upload size in megabytes.",
        ge=1,
    )
class AppConfig(BaseModel):
    """Application-level configuration."""

    default_provider: LLMProviderConfig = Field(default_factory=LLMProviderConfig)
    storage_path: str = "~/.academic_assistant"
    embedding_model: str = "text-embedding-3-small"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    verbose: bool = False

    # Middleware / Observability
    log_dir: Optional[str] = None
    json_logging: bool = False
    enable_tracing: bool = False

    # Model routing overrides (task_complexity -> model_name)
    model_routes: dict[str, str] = Field(default_factory=dict)

    # Export
    export_dir: str = "~/.academic_assistant/exports"

    # Production Hardening
    deterministic: DeterministicConfig = Field(default_factory=DeterministicConfig)
    pii: PIIConfig = Field(default_factory=PIIConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


class ExportConfig(BaseModel):
    """Configuration for document export."""

    output_dir: str = "~/.academic_assistant/exports"
    latex_compiler: str = "latexmk"
    latex_compiler_args: list[str] = Field(
        default_factory=lambda: ["-pdf", "-interaction=nonstopmode", "-halt-on-error"]
    )
    default_style: CitationStyle = CitationStyle.APA
    open_pdf: bool = False
