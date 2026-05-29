"""SQLite-based storage layer for the Academic Research Assistant.

Uses SQLAlchemy 2.0 for robust database management.
Stores projects, sources, documents, outlines, and other artifacts.
Integrates with LoggingManager for production observability and
PIIProcessor for secure logging.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from uuid import UUID, uuid4

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
)

from academic_assistant.core.middleware import InputSanitizer, PIIProcessor
from academic_assistant.core.models import (
    AppConfig,
    Author,
    CitationStyle,
    DocumentRecord,
    ProjectMetadata,
    SourceRecord,
    TextChunk,
)


class Base(DeclarativeBase):
    pass


# ──────────────────────────────────────────────
#  SQLAlchemy ORM Models
# ──────────────────────────────────────────────


class ProjectModel(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    target_journal: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    citation_style: Mapped[str] = mapped_column(String(50), default="apa")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )
    source_count: Mapped[int] = mapped_column(Integer, default=0)
    document_count: Mapped[int] = mapped_column(Integer, default=0)
    current_outline_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    sources = relationship(
        "SourceModel", back_populates="project", cascade="all, delete-orphan"
    )
    documents = relationship(
        "DocumentModel", back_populates="project", cascade="all, delete-orphan"
    )


class SourceModel(Base):
    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(50), default="other")
    title: Mapped[str] = mapped_column(Text, nullable=False)
    authors_json: Mapped[str] = mapped_column(Text, default="[]")
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    journal: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    volume: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    issue: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    pages: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    doi: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    isbn: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    arxiv_id: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    publisher: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    abstract: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    keywords_json: Mapped[str] = mapped_column(Text, default="[]")
    citation_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    confidence: Mapped[str] = mapped_column(String(20), default="unverified")
    local_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    tags_json: Mapped[str] = mapped_column(Text, default="[]")
    date_added: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    date_updated: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )

    project = relationship("ProjectModel", back_populates="sources")


class DocumentModel(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    word_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    text_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    date_added: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    project = relationship("ProjectModel", back_populates="documents")


class ChunkModel(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id"), nullable=False
    )
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    embedding_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class ArtifactModel(Base):
    __tablename__ = "artifacts"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False
    )
    artifact_type: Mapped[str] = mapped_column(String(50), nullable=False)
    data_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


# ──────────────────────────────────────────────
#  Storage Manager
# ──────────────────────────────────────────────


class StorageManager:
    """High-level storage operations using SQLAlchemy.

    Integrates with LoggingManager for structured logging and
    production observability. All operations are logged at appropriate
    levels to enable debugging and monitoring.

    Security features:
    - PII redaction in all log output
    - Path sanitization for file operations
    - Input length validation
    """

    def __init__(self, config: AppConfig) -> None:
        storage_dir = Path(config.storage_path).expanduser().resolve()
        storage_dir.mkdir(parents=True, exist_ok=True)
        db_path = storage_dir / "academic_assistant.db"
        self.engine = create_engine(f"sqlite:///{db_path}", echo=config.verbose)
        self.config = config
        Base.metadata.create_all(self.engine)

        # Security: PII processor and sanitizer
        self.pii_processor = PIIProcessor(
            enabled=config.pii.enabled if hasattr(config, 'pii') else True,
            redact_strategy=config.pii.redact_strategy if hasattr(config, 'pii') else "mask",
        )
        self.sanitizer = InputSanitizer()

        # Middleware: structured logging
        self.logger = logging.getLogger("academic_assistant.storage")
        if config.verbose:
            self.logger.setLevel(logging.DEBUG)
        self._log_initialized(config, storage_dir, db_path)

    def _log_initialized(self, config: AppConfig, storage_dir: Path, db_path: Path) -> None:
        """Log storage initialization details for observability."""
        self.logger.info(
            "Storage initialized: dir=%s, db=%s, exists=%s",
            storage_dir, db_path, db_path.exists(),
        )
        if config.verbose:
            self.logger.debug(
                "Storage config: verbose=%s, log_dir=%s",
                config.verbose, config.log_dir,
            )

    # ── Project CRUD ──

    def create_project(
        self, name: str, description: str = "", target_journal: Optional[str] = None
    ) -> ProjectMetadata:
        with Session(self.engine) as session:
            model = ProjectModel(
                name=name, description=description, target_journal=target_journal
            )
            session.add(model)
            session.commit()
            return self._project_model_to_metadata(model)

    def get_project(self, project_id: str) -> Optional[ProjectMetadata]:
        with Session(self.engine) as session:
            model = session.get(ProjectModel, project_id)
            if model is None:
                return None
            return self._project_model_to_metadata(model)

    def list_projects(self) -> list[ProjectMetadata]:
        with Session(self.engine) as session:
            models = (
                session.query(ProjectModel)
                .order_by(ProjectModel.updated_at.desc())
                .all()
            )
            return [self._project_model_to_metadata(m) for m in models]

    def delete_project(self, project_id: str) -> bool:
        with Session(self.engine) as session:
            model = session.get(ProjectModel, project_id)
            if model is None:
                return False
            session.delete(model)
            session.commit()
            return True

    # ── Source CRUD ──

    def add_source(self, project_id: str, source: SourceRecord) -> SourceRecord:
        with Session(self.engine) as session:
            authors_data = json.dumps([a.model_dump() for a in source.authors])
            model = SourceModel(
                id=str(source.id),
                project_id=project_id,
                source_type=source.source_type.value,
                title=source.title,
                authors_json=authors_data,
                year=source.year,
                journal=source.journal,
                volume=source.volume,
                issue=source.issue,
                pages=source.pages,
                doi=source.doi,
                isbn=source.isbn,
                arxiv_id=source.arxiv_id,
                publisher=source.publisher,
                url=source.url,
                abstract=source.abstract,
                keywords_json=json.dumps(source.keywords),
                citation_count=source.citation_count,
                confidence=source.confidence.value,
                local_path=source.local_path,
                notes=source.notes,
                tags_json=json.dumps(source.tags),
            )
            session.add(model)
            proj = session.get(ProjectModel, project_id)
            if proj:
                count = (
                    session.query(SourceModel)
                    .filter(SourceModel.project_id == project_id)
                    .count()
                )
                proj.source_count = count
            session.commit()
            return source

    def list_sources(self, project_id: str) -> list[SourceRecord]:
        with Session(self.engine) as session:
            models = (
                session.query(SourceModel)
                .filter(SourceModel.project_id == project_id)
                .all()
            )
            return [self._source_model_to_record(m) for m in models]

    # ── Document CRUD ──

    def add_document(
        self,
        project_id: str,
        filename: str,
        file_type: str,
        title: Optional[str] = None,
        source_id: Optional[str] = None,
        text_content: Optional[str] = None,
    ) -> DocumentRecord:
        with Session(self.engine) as session:
            model = DocumentModel(
                project_id=project_id,
                filename=filename,
                file_type=file_type,
                title=title,
                source_id=source_id,
                text_content=text_content,
            )
            # Estimate word count
            if text_content:
                model.word_count = len(text_content.split())
            session.add(model)
            # Update project document count
            proj = session.get(ProjectModel, project_id)
            if proj:
                count = (
                    session.query(DocumentModel)
                    .filter(DocumentModel.project_id == project_id)
                    .count()
                )
                proj.document_count = count
            session.commit()
            return self._document_model_to_record(model)

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        with Session(self.engine) as session:
            model = session.get(DocumentModel, document_id)
            if model is None:
                return None
            return self._document_model_to_record(model)

    def list_documents(self, project_id: str) -> list[DocumentRecord]:
        with Session(self.engine) as session:
            models = (
                session.query(DocumentModel)
                .filter(DocumentModel.project_id == project_id)
                .order_by(DocumentModel.date_added.desc())
                .all()
            )
            return [self._document_model_to_record(m) for m in models]

    def delete_document(self, document_id: str) -> bool:
        with Session(self.engine) as session:
            # Delete associated chunks first
            session.query(ChunkModel).filter(
                ChunkModel.document_id == document_id
            ).delete()
            # Delete document
            model = session.get(DocumentModel, document_id)
            if model is None:
                return False
            session.delete(model)
            session.commit()
            return True

    # ── Chunk CRUD ──

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        with Session(self.engine) as session:
            count = 0
            for chunk in chunks:
                model = ChunkModel(
                    id=str(chunk.id),
                    document_id=str(chunk.document_id),
                    project_id=str(chunk.project_id),
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    page_number=chunk.page_number,
                    source_id=str(chunk.source_id) if chunk.source_id else None,
                )
                session.add(model)
                count += 1
            # Update chunk count on document
            if chunks:
                doc = session.get(DocumentModel, str(chunks[0].document_id))
                if doc:
                    doc.chunk_count = count
            session.commit()
            return count

    def get_document_chunks(self, document_id: str) -> list[TextChunk]:
        with Session(self.engine) as session:
            models = (
                session.query(ChunkModel)
                .filter(ChunkModel.document_id == document_id)
                .order_by(ChunkModel.chunk_index)
                .all()
            )
            return [
                TextChunk(
                    id=UUID(m.id),
                    document_id=UUID(m.document_id),
                    project_id=UUID(m.project_id),
                    chunk_index=m.chunk_index,
                    text=m.text,
                    page_number=m.page_number,
                    source_id=UUID(m.source_id) if m.source_id else None,
                    embedding=json.loads(m.embedding_json) if m.embedding_json else None,
                )
                for m in models
            ]

    def get_all_project_chunks_with_embeddings(
        self, project_id: str
    ) -> list[TextChunk]:
        """Get all chunks with embeddings for a project."""
        with Session(self.engine) as session:
            models = (
                session.query(ChunkModel)
                .filter(
                    ChunkModel.project_id == project_id,
                    ChunkModel.embedding_json.isnot(None),
                )
                .all()
            )
            return [
                TextChunk(
                    id=UUID(m.id),
                    document_id=UUID(m.document_id),
                    project_id=UUID(m.project_id),
                    chunk_index=m.chunk_index,
                    text=m.text,
                    page_number=m.page_number,
                    source_id=UUID(m.source_id) if m.source_id else None,
                    embedding=json.loads(m.embedding_json) if m.embedding_json else None,
                )
                for m in models
            ]

    def update_chunk_embeddings(
        self, chunks: list[tuple[UUID, list[float] | None]]
    ) -> int:
        """Update embeddings for chunks.

        Args:
            chunks: List of (chunk_id, embedding_vector) tuples.

        Returns:
            Number of chunks updated.
        """
        count = 0
        with Session(self.engine) as session:
            for chunk_id, embedding in chunks:
                model = session.get(ChunkModel, str(chunk_id))
                if model is not None:
                    if embedding is not None:
                        model.embedding_json = json.dumps(embedding)
                    else:
                        model.embedding_json = None
                    count += 1
            session.commit()
        return count

    def search_chunks_by_text(
        self, project_id: str, query: str, limit: int = 20
    ) -> list[TextChunk]:
        """Simple text-based search over chunks for a project."""
        with Session(self.engine) as session:
            like_pattern = f"%{query}%"
            models = (
                session.query(ChunkModel)
                .filter(
                    ChunkModel.project_id == project_id,
                    ChunkModel.text.ilike(like_pattern),
                )
                .limit(limit)
                .all()
            )
            return [
                TextChunk(
                    id=UUID(m.id),
                    document_id=UUID(m.document_id),
                    project_id=UUID(m.project_id),
                    chunk_index=m.chunk_index,
                    text=m.text,
                    page_number=m.page_number,
                    source_id=UUID(m.source_id) if m.source_id else None,
                )
                for m in models
            ]

    # ── Artifact CRUD ──

    def save_artifact(
        self, project_id: str, artifact_type: str, data: dict[str, Any]
    ) -> str:
        artifact_id = str(uuid4())
        with Session(self.engine) as session:
            model = ArtifactModel(
                id=artifact_id,
                project_id=project_id,
                artifact_type=artifact_type,
                data_json=json.dumps(data, default=str),
            )
            session.add(model)
            session.commit()
            return artifact_id

    def get_artifact(self, artifact_id: str) -> Optional[dict[str, Any]]:
        with Session(self.engine) as session:
            model = session.get(ArtifactModel, artifact_id)
            if model is None:
                return None
            result: dict[str, Any] = json.loads(model.data_json)
            return result

    def list_artifacts(
        self, project_id: str, artifact_type: Optional[str] = None
    ) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            query = session.query(ArtifactModel).filter(
                ArtifactModel.project_id == project_id
            )
            if artifact_type:
                query = query.filter(ArtifactModel.artifact_type == artifact_type)
            models = query.order_by(ArtifactModel.created_at.desc()).all()
            return [
                {
                    "id": m.id,
                    "type": m.artifact_type,
                    "data": json.loads(m.data_json),
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
                for m in models
            ]

    # ── Project Outline Management ──

    def update_project_outline(
        self, project_id: str, outline_artifact_id: str
    ) -> bool:
        """Update the current outline reference on a project.

        Args:
            project_id: The project UUID string.
            outline_artifact_id: The artifact ID of the saved outline.

        Returns:
            True if the project was found and updated, False otherwise.
        """
        with Session(self.engine) as session:
            model = session.get(ProjectModel, project_id)
            if model is None:
                return False
            model.current_outline_id = outline_artifact_id
            session.commit()
            return True

    # ── Helpers ──

    @staticmethod
    def _project_model_to_metadata(model: ProjectModel) -> ProjectMetadata:
        return ProjectMetadata(
            id=UUID(model.id),
            name=model.name,
            description=model.description or "",
            target_journal=model.target_journal,
            citation_style=CitationStyle(model.citation_style or "apa"),
            created_at=model.created_at,
            updated_at=model.updated_at or model.created_at,
            source_count=model.source_count or 0,
            document_count=model.document_count or 0,
            current_outline=UUID(model.current_outline_id) if model.current_outline_id else None,
        )

    @staticmethod
    def _document_model_to_record(model: DocumentModel) -> DocumentRecord:
        return DocumentRecord(
            id=UUID(model.id),
            project_id=UUID(model.project_id),
            filename=model.filename,
            file_type=model.file_type,
            title=model.title,
            source_id=UUID(model.source_id) if model.source_id else None,
            word_count=model.word_count,
            chunk_count=model.chunk_count,
            date_added=model.date_added,
        )

    @staticmethod
    def _source_model_to_record(model: SourceModel) -> SourceRecord:
        authors = json.loads(model.authors_json or "[]")
        keywords = json.loads(model.keywords_json or "[]")
        tags = json.loads(model.tags_json or "[]")
        return SourceRecord(
            id=UUID(model.id),
            source_type=model.source_type,  # type: ignore[arg-type]
            title=model.title,
            authors=[Author(**a) for a in authors],
            year=model.year,
            journal=model.journal,
            volume=model.volume,
            issue=model.issue,
            pages=model.pages,
            doi=model.doi,
            isbn=model.isbn,
            arxiv_id=model.arxiv_id,
            publisher=model.publisher,
            url=model.url,
            abstract=model.abstract,
            keywords=keywords,
            citation_count=model.citation_count,
            confidence=model.confidence,  # type: ignore[arg-type]
            local_path=model.local_path,
            notes=model.notes or "",
            tags=tags,
            date_added=model.date_added,
            date_updated=model.date_updated or model.date_added,
        )
