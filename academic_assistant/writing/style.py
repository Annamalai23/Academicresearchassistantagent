"""Writing style profiling from past papers.

Analyzes a researcher's past documents to build a StyleProfile
capturing sentence structure, vocabulary patterns, hedging frequency,
citation density, and other stylistic characteristics.
"""

from __future__ import annotations

import re
from typing import Optional, TypedDict

from academic_assistant.core.llm import LLMClient
from academic_assistant.core.models import StyleProfile
from academic_assistant.core.storage import StorageManager

# ──────────────────────────────────────────────
#  Prompt
# ──────────────────────────────────────────────

STYLE_ANALYSIS_SYSTEM_PROMPT = (
    "You are an expert in academic writing style analysis and computational linguistics. "
    "Analyze the provided document excerpts and produce a structured style profile. "
    "Focus on measurable, objective characteristics of the writing style.\n\n"
    "In particular:\n"
    "1. **Preferred section patterns** — How does the author typically structure "
    "their writing? (e.g., 'Problem-solution', 'Data-interpretation-conclusion', "
    "'Claim-evidence-implication')\n"
    "2. **Transition patterns** — What transition words or phrases does the "
    "author favor? (e.g., 'Furthermore', 'In contrast', 'We hypothesize')\n"
    "3. **Voice notes** — Describe the author's overall voice: is it assertive, "
    "cautious, narrative-driven, data-heavy? Use concrete examples.\n"
    "4. **Sample sentences** — Extract 3-5 representative sentences that "
    "exemplify the writing style.\n\n"
    "Be specific and evidence-based. Reference actual passages from the text."
)

STYLE_ANALYSIS_USER_PROMPT_TEMPLATE = """\
Analyze the writing style from the following documents and produce a detailed style profile.

## Documents Analyzed
{document_info}

## Statistical Measurements
{sample_measurements}

## Instructions
- Identify preferred section patterns (how the author organizes arguments)
- List common transition phrases and patterns
- Describe the author's voice with concrete examples
- Extract 3-5 representative sample sentences
- Note any distinctive stylistic characteristics
"""

# ──────────────────────────────────────────────
#  Helper: Document Statistics
# ──────────────────────────────────────────────

# Common hedging words (academic English)
HEDGING_WORDS: set[str] = {
    "may", "might", "could", "would", "can", "perhaps", "possibly",
    "probably", "likely", "suggests", "suggest", "indicates", "indicate",
    "appears", "appear", "seems", "seem", "tends", "tend", "speculate",
    "speculative", "potential", "potentially", "arguably", "somewhat",
    "relatively", "generally", "broadly", "plausible", "plausibly",
    "conceivable", "conceivably", "presumably", "putative", "putatively",
    "not necessarily", "to some extent", "in part",
}

# Common transition phrases
TRANSITION_PATTERNS: list[str] = [
    r"\\bfurthermore\\b", r"\\bmoreover\\b", r"\\bhowever\\b",
    r"\\bin contrast\\b", r"\\bconsequently\\b", r"\\btherefore\\b",
    r"\\bnevertheless\\b", r"\\bnonetheless\\b", r"\\bin addition\\b",
    r"\\badditionally\\b", r"\\bon the other hand\\b",
    r"\\bas a result\\b", r"\\bfor example\\b", r"\\bfor instance\\b",
    r"\\bspecifically\\b", r"\\bin particular\\b", r"\\bfirst(ly)?\\b",
    r"\\bsecond(ly)?\\b", r"\\bthird(ly)?\\b", r"\\bfinally\\b",
    r"\\bbuilding on\\b", r"\\bextending\\b", r"\\bbased on\\b",
    r"\\bin this paper\\b", r"\\bwe propose\\b", r"\\bwe argue\\b",
    r"\\bwe hypothesize\\b", r"\\bwe demonstrate\\b", r"\\bwe show\\b",
    r"\\bwe find\\b", r"\\bour results\\b", r"\\bour analysis\\b",
]

CITATION_PATTERN = re.compile(r"\([^)]*\d{4}[^)]*\)|\[\d[^\]]*\]|@[a-zA-Z0-9_:-]+")


class TextStats(TypedDict, total=False):
    """Statistical measurements extracted from document text."""

    avg_sentence_length: float
    sentence_length_std: float
    vocabulary_richness: float
    hedging_frequency: float
    citation_density: float
    total_words: int
    total_sentences: int
    unique_words: int
    sample_transitions: list[str]


def _extract_sentences(text: str) -> list[str]:
    """Split text into sentences using a simple regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def _compute_statistics(text: str) -> TextStats:
    """Compute quantitative writing statistics from text."""
    sentences = _extract_sentences(text)
    if not sentences:
        return TextStats()

    words = text.split()
    total_words = len(words)
    total_sentences = len(sentences)

    # Sentence lengths
    sentence_lengths = [len(s.split()) for s in sentences]
    avg_length = sum(sentence_lengths) / total_sentences if total_sentences else 0.0
    variance = (
        sum((sl - avg_length) ** 2 for sl in sentence_lengths) / total_sentences
        if total_sentences > 1
        else 0.0
    )
    std_length = variance ** 0.5

    # Vocabulary richness (type-token ratio)
    unique_words = set(w.lower().strip(".,!?;:()\"'") for w in words)
    ttr = len(unique_words) / total_words if total_words else 0.0

    # Hedging frequency
    hedging_count = sum(
        1 for w in words if w.lower().strip(".,!?;:()\"'") in HEDGING_WORDS
    )
    hedging_freq = hedging_count / total_words if total_words else 0.0

    # Citation density
    citation_matches = CITATION_PATTERN.findall(text)
    citation_density = len(citation_matches) / total_sentences if total_sentences else 0.0

    # Transition patterns
    found_transitions: list[str] = []
    for pattern in TRANSITION_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            found_transitions.append(matches[0])

    return TextStats(
        avg_sentence_length=round(avg_length, 2),
        sentence_length_std=round(std_length, 2),
        vocabulary_richness=round(ttr, 3),
        hedging_frequency=round(hedging_freq, 4),
        citation_density=round(citation_density, 2),
        total_words=total_words,
        total_sentences=total_sentences,
        unique_words=len(unique_words),
        sample_transitions=found_transitions[:10],
    )


# ──────────────────────────────────────────────
#  Style Learner
# ──────────────────────────────────────────────


class StyleLearner:
    """Learn a researcher's writing style from their past documents.

    Analyzes uploaded documents to produce a StyleProfile capturing:
    - Sentence length statistics
    - Vocabulary richness (type-token ratio)
    - Hedging frequency
    - Citation density
    - Transition patterns
    - Overall voice description
    """

    def __init__(
        self,
        storage: StorageManager,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.storage = storage
        self.llm = llm_client or LLMClient()

    def learn(
        self,
        project_id: str,
        document_ids: Optional[list[str]] = None,
    ) -> StyleProfile:
        """Build a writing style profile from the project's documents.

        Args:
            project_id: The project UUID string.
            document_ids: Optional list of specific document UUIDs to analyze.
                If None, all documents in the project are analyzed.

        Returns:
            A StyleProfile with statistical measurements and qualitative analysis.
        """
        # 1. Load documents
        documents = self.storage.list_documents(project_id)
        if not documents:
            raise ValueError(
                "No documents found in project. "
                "Ingest papers first via 'acad ingest'."
            )

        if document_ids:
            documents = [d for d in documents if str(d.id) in document_ids]

        if not documents:
            raise ValueError("No matching documents found.")

        # 2. Collect text content from documents
        doc_texts: list[tuple[str, str]] = []  # (filename, text_content_snippet)
        all_text = ""

        for doc in documents:
            text_content = self._get_document_text(str(doc.id))
            if text_content:
                doc_texts.append((doc.filename, text_content[:2000]))
                all_text += f"\n\n=== Document: {doc.filename} ===\n\n{text_content}"

        if not all_text.strip():
            raise ValueError(
                "No text content found in documents. "
                "Documents may need to be re-ingested with text extraction."
            )

        # 3. Compute statistics
        stats = _compute_statistics(all_text)

        # 4. Build prompt for qualitative analysis
        doc_info_lines: list[str] = []
        for filename, snippet in doc_texts:
            doc_info_lines.append(
                f"Document: {filename}\n"
                f"Excerpt: {snippet[:500]}...\n"
            )

        transitions_str = (
            ", ".join(stats.get("sample_transitions", [])[:5])
            or "None detected"
        )
        sample_measurements = (
            f"- Average sentence length: {stats.get('avg_sentence_length', 'N/A')} words\n"
            f"- Sentence length std: {stats.get('sentence_length_std', 'N/A')}\n"
            f"- Vocabulary richness (TTR): {stats.get('vocabulary_richness', 'N/A')}\n"
            f"- Hedging frequency: {stats.get('hedging_frequency', 'N/A')}\n"
            f"- Citation density: {stats.get('citation_density', 'N/A')} "
            "citations/sentence\n"
            f"- Total words analyzed: {stats.get('total_words', 0)}\n"
            f"- Unique words: {stats.get('unique_words', 0)}\n"
            f"- Sample transitions: {transitions_str}\n"
        )

        user_prompt = STYLE_ANALYSIS_USER_PROMPT_TEMPLATE.format(
            document_info="\n".join(doc_info_lines),
            sample_measurements=sample_measurements,
        )

        # 5. Generate qualitative style analysis via LLM
        style_profile = self.llm.generate_structured(
            response_model=StyleProfile,
            system_prompt=STYLE_ANALYSIS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # 6. Merge in quantitative measurements
        if stats.get("avg_sentence_length") is not None:
            style_profile.average_sentence_length = stats["avg_sentence_length"]
        if stats.get("sentence_length_std") is not None:
            style_profile.sentence_length_std = stats["sentence_length_std"]
        if stats.get("vocabulary_richness") is not None:
            style_profile.vocabulary_richness = stats["vocabulary_richness"]
        if stats.get("hedging_frequency") is not None:
            style_profile.hedging_frequency = stats["hedging_frequency"]
        if stats.get("citation_density") is not None:
            style_profile.citation_density = stats["citation_density"]

        # Detect transition patterns from stats
        if stats.get("sample_transitions"):
            style_profile.transition_patterns = stats["sample_transitions"]

        # 7. Save as artifact
        self.storage.save_artifact(
            project_id=project_id,
            artifact_type="style_profile",
            data=style_profile.model_dump(),
        )

        return style_profile

    def _get_document_text(self, document_id: str) -> Optional[str]:
        """Retrieve the full text content of a document from storage."""
        from sqlalchemy import text

        with self.storage.engine.connect() as conn:
            result = conn.execute(
                text("SELECT text_content FROM documents WHERE id = :id"),
                {"id": document_id},
            ).fetchone()
            return result[0] if result else None
