"""Literature review synthesis pipeline.

Orchestrates the full literature review workflow:
1. Load sources and chunks from storage
2. Vector search for relevant chunks
3. LLM-powered theme extraction and gap analysis
4. Evidence linking via vector similarity
5. Artifact persistence
"""

from __future__ import annotations

import logging
from typing import Optional
from uuid import UUID, uuid4

from academic_assistant.core.config import load_config
from academic_assistant.core.llm import LLMClient
from academic_assistant.core.models import (
    ConfidenceLevel,
    EvidenceSpan,
    LiteratureMap,
    SourceRecord,
    TextChunk,
)
from academic_assistant.core.storage import StorageManager
from academic_assistant.retrieval.vector_store import VectorStore

# ──────────────────────────────────────────────
#  Prompts
# ──────────────────────────────────────────────

LITERATURE_REVIEW_SYSTEM_PROMPT = (
    "You are an expert academic research methodologist and literature review "
    "specialist. Your role is to analyze scholarly sources "
    "and identify:\n"
    "1. **Key themes** — recurring topics, methodological approaches, "
    "theoretical frameworks\n"
    "2. **Research gaps** — unanswered questions, methodological limitations, "
    "under-explored areas\n"
    "3. **Trends** — emerging directions, shifts in the field, "
    "notable patterns\n\n"
    "Base your analysis strictly on the provided sources and text excerpts. "
    "Cite specific sources using their UUIDs (provided as 'Source ID'). "
    "Be precise, structured, and evidence-grounded. "
    "Flag uncertainty explicitly rather than fabricating findings."
)

LITERATURE_REVIEW_USER_PROMPT_TEMPLATE = """
I need you to synthesize the following academic sources into a structured literature map.

## Sources
{source_descriptions}

## Relevant Text Excerpts
{chunk_excerpts}

## Instructions
1. Identify the **most salient themes** across these sources. For each theme:
   - Give it a concise name
   - Describe it in 2-3 sentences
   - List the UUIDs of supporting sources
   - Rate salience from 0.0 (minor) to 1.0 (central)

2. Identify **research gaps** — what is missing, unresolved, or under-explored:
   - Describe each gap
   - Link it to related themes
   - Suggest a proposed direction

3. Identify **key trends** — methodological shifts, emerging areas, notable patterns

Consider the number of sources, the diversity of perspectives, and the depth of evidence available.

Topic scope: {topic}
"""

# ──────────────────────────────────────────────
#  Synthesizer
# ──────────────────────────────────────────────


class LiteratureReviewSynthesizer:
    """Orchestrate a full literature review for a project.

    Steps:
    1. Load all sources and document chunks from the project
    2. Use vector search to find relevant chunks
    3. Feed sources + relevant chunks to the LLM → LiteratureMap
    4. Post-process evidence spans for each theme via vector search
    5. Save the LiteratureMap as an artifact
    """

    def __init__(
        self,
        storage: StorageManager,
        llm_client: Optional[LLMClient] = None,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self.storage = storage
        self.llm = llm_client or LLMClient()
        cfg = load_config()
        self.vector_store = vector_store or VectorStore(cfg)

    def run(
        self,
        project_id: str,
        topic: str = "",
        top_k_chunks: int = 30,
        evidence_per_theme: int = 5,
    ) -> LiteratureMap:
        """Execute the full literature review pipeline.

        Args:
            project_id: The project UUID string.
            topic: Optional topic description to scope the review.
            top_k_chunks: Number of top chunks to include in LLM context.
            evidence_per_theme: Number of evidence spans to attach per theme.

        Returns:
            The generated LiteratureMap with themes, gaps, and trends.
        """
        # 1. Load sources
        sources = self.storage.list_sources(project_id)
        if not sources:
            raise ValueError(
                "No sources found in project. "
                "Add sources first via 'acad search' or 'acad ingest'."
            )

        # 2. Load chunks with embeddings
        chunks_with_emb = self.storage.get_all_project_chunks_with_embeddings(project_id)

        # 3. Vector search for relevant chunks
        relevant_chunks: list[tuple[TextChunk, float]] = []
        if chunks_with_emb:
            search_query = topic or " ".join(s.title for s in sources[:5])
            try:
                relevant_chunks = self.vector_store.search_project_chunks(
                    query=search_query,
                    chunks=chunks_with_emb,
                    top_k=top_k_chunks,
                )
            except Exception:
                # Fall back to first chunks if vector search fails (e.g. no API key)
                logging.warning(
                    "Vector search failed, falling back to first %d chunks",
                    top_k_chunks,
                )
                relevant_chunks = [(c, 0.0) for c in chunks_with_emb[:top_k_chunks]]

        # 4. Build LLM context
        source_descriptions = self._format_sources(sources)
        chunk_excerpts = self._format_chunks(relevant_chunks)

        user_prompt = LITERATURE_REVIEW_USER_PROMPT_TEMPLATE.format(
            topic=topic or "the research area covered by the provided sources",
            source_descriptions=source_descriptions,
            chunk_excerpts=chunk_excerpts,
        )

        # 5. Generate structured literature map
        literature_map = self.llm.generate_structured(
            response_model=LiteratureMap,
            system_prompt=LITERATURE_REVIEW_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # Populate metadata
        literature_map.topic = topic or "Literature Review"
        literature_map.sources_considered = len(sources)
        literature_map.sources_included = sources

        # 6. Post-process: attach evidence spans to each theme
        evidence_query = literature_map.search_query or topic
        literature_map = self._attach_evidence_spans(
            literature_map=literature_map,
            sources=sources,
            chunks_with_emb=chunks_with_emb,
            evidence_per_theme=evidence_per_theme,
            query=evidence_query,
        )

        # 7. Save as artifact
        self.storage.save_artifact(
            project_id=project_id,
            artifact_type="literature_map",
            data=literature_map.model_dump(),
        )

        return literature_map

    # ── Internal helpers ──

    def _format_sources(self, sources: list[SourceRecord]) -> str:
        """Format sources into a readable block for the LLM prompt."""
        lines: list[str] = []
        for s in sources:
            authors_str = "; ".join(a.full_name for a in s.authors[:4])
            if len(s.authors) > 4:
                authors_str += " et al."
            lines.append(
                f"Source ID: {s.id}\n"
                f"  Title: {s.title}\n"
                f"  Authors: {authors_str}\n"
                f"  Year: {s.year or 'N/A'}\n"
                f"  Journal: {s.journal or 'N/A'}\n"
                f"  DOI: {s.doi or 'N/A'}\n"
                f"  Abstract: {s.abstract or 'N/A'}\n"
                f"  Keywords: {', '.join(s.keywords) if s.keywords else 'N/A'}\n"
            )
        return "\n".join(lines)

    def _format_chunks(self, chunks: list[tuple[TextChunk, float]]) -> str:
        """Format relevant chunks into a readable block for the LLM prompt."""
        lines: list[str] = []
        for i, (chunk, score) in enumerate(chunks, 1):
            text_preview = chunk.text[:300].replace("\n", " ")
            lines.append(
                f"Excerpt {i} (relevance: {score:.3f}) [chunk {chunk.chunk_index}, "
                f"page {chunk.page_number or 'N/A'}, source {chunk.source_id or 'unknown'}]:\n"
                f"  \"{text_preview}...\"\n"
            )
        return "\n".join(lines)

    def _attach_evidence_spans(
        self,
        literature_map: LiteratureMap,
        sources: list[SourceRecord],
        chunks_with_emb: list[TextChunk],
        evidence_per_theme: int,
        query: str,
    ) -> LiteratureMap:
        """Find relevant chunks per theme and attach as EvidenceSpan objects."""
        if not chunks_with_emb:
            return literature_map

        source_map: dict[str, SourceRecord] = {str(s.id): s for s in sources}

        for theme in literature_map.themes:
            # Use vector search to find chunks relevant to this specific theme
            try:
                theme_chunks = self.vector_store.search_project_chunks(
                    query=f"{query} {theme.name}: {theme.description}",
                    chunks=chunks_with_emb,
                    top_k=evidence_per_theme,
                )
            except Exception:
                logging.warning(
                    "Vector search failed for theme '%s', skipping evidence linking",
                    theme.name,
                )
                theme_chunks = []

            for chunk, score in theme_chunks:
                source_title = "Unknown source"
                chunk_source_id: UUID | None = chunk.source_id
                if chunk_source_id:
                    src = source_map.get(str(chunk_source_id))
                    if src:
                        source_title = src.title
                else:
                    # No source_id on chunk; use the first source's UUID or generate one
                    if sources:
                        chunk_source_id = UUID(str(sources[0].id))
                    else:
                        chunk_source_id = uuid4()
                    source_title = "Unknown source (unlinked chunk)"

                evidence = EvidenceSpan(
                    source_id=chunk_source_id,
                    source_title=source_title,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text[:500],
                    confidence=(
                        ConfidenceLevel.HIGH
                        if score > 0.7
                        else ConfidenceLevel.MEDIUM if score > 0.4
                        else ConfidenceLevel.LOW
                    ),
                )
                theme.evidence_spans.append(evidence)

        return literature_map
