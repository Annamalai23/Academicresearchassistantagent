"""Paper outline generation from literature review results.

Takes a LiteratureMap (themes, gaps, trends) and optional ResearchQuestionSet
and generates a structured paper outline with sections, evidence needs, and
word count estimates.
"""

from __future__ import annotations

from typing import Optional

from academic_assistant.core.llm import LLMClient
from academic_assistant.core.models import (
    LiteratureMap,
    Outline,
    ResearchQuestionSet,
    Section,
)
from academic_assistant.core.storage import StorageManager

# ──────────────────────────────────────────────
#  Prompts
# ──────────────────────────────────────────────

OUTLINE_SYSTEM_PROMPT = (
    "You are an expert academic writing consultant and research methodologist. "
    "Your role is to help a scholar structure a compelling research paper outline. "
    "Based on the provided literature review (themes, gaps, trends) and research "
    "questions, generate a well-organized paper outline.\n\n"
    "For each section, specify:\n"
    "1. **Title** — A clear, descriptive section heading\n"
    "2. **Level** — 1 for top-level section, 2 for subsection, etc.\n"
    "3. **Goal** — What this section should accomplish in 1-2 sentences\n"
    "4. **Evidence needed** — Specific types of evidence or sources required\n"
    "5. **Estimated word count** — Realistic word count target for the section\n\n"
    "Structure the outline following standard academic paper conventions:\n"
    "- Introduction (context, gap, research question, contribution)\n"
    "- Literature Review / Related Work (if warranted)\n"
    "- Methodology / Approach\n"
    "- Results / Findings\n"
    "- Discussion\n"
    "- Conclusion\n\n"
    "Include an abstract goal statement. Ensure the narrative flows logically "
    "from one section to the next. Consider the target journal's conventions "
    "where applicable.\n"
    "Be realistic about section lengths — a typical research paper is 6,000-10,000 words."
)

OUTLINE_USER_PROMPT_TEMPLATE = """\
Based on the following literature review and research questions, generate a detailed paper outline.

## Topic
{topic}

## Research Themes
{themes_text}

## Research Gaps
{gaps_text}

## Key Trends
{trends_text}

## Research Questions
{questions_text}

## Target Journal
{target_journal}

## Instructions
- Generate a complete paper outline with all major sections and subsections
- Each section should have a clear goal and list what evidence is needed
- Provide realistic word count estimates for each section
- Total paper should be between 6,000-10,000 words
- Structure sections to tell a coherent narrative arc
- Reference the research questions, themes, and gaps to ensure alignment
"""

# ──────────────────────────────────────────────
#  Generator
# ──────────────────────────────────────────────


class OutlineGenerator:
    """Generate structured paper outlines from a literature review.

    Can work with existing LiteratureMap and ResearchQuestionSet artifacts,
    or run the review pipeline on-the-fly if needed.
    """

    def __init__(
        self,
        storage: StorageManager,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.storage = storage
        self.llm = llm_client or LLMClient()

    def generate(
        self,
        project_id: str,
        literature_map: Optional[LiteratureMap] = None,
        research_questions: Optional[ResearchQuestionSet] = None,
        target_journal: str = "",
    ) -> Outline:
        """Generate a paper outline from the project's literature review.

        Args:
            project_id: The project UUID string.
            literature_map: Optional existing LiteratureMap. If None, loads
                the most recent one from artifacts.
            research_questions: Optional existing ResearchQuestionSet. If None,
                loads the most recent one from artifacts.
            target_journal: Optional target journal name for formatting guidance.

        Returns:
            An Outline with sections, evidence needs, and word count estimates.
        """
        # 1. Load or use provided literature map
        if literature_map is None:
            literature_map = self._load_latest_literature_map(project_id)
            if literature_map is None:
                # Auto-run literature review
                from academic_assistant.review.synthesizer import (
                    LiteratureReviewSynthesizer,
                )
                synthesizer = LiteratureReviewSynthesizer(storage=self.storage, llm_client=self.llm)
                literature_map = synthesizer.run(project_id=project_id)

        # 2. Load or use provided research questions
        if research_questions is None:
            research_questions = self._load_latest_questions(project_id)
            if research_questions is None:
                # Auto-generate questions
                from academic_assistant.review.questions import (
                    ResearchQuestionGenerator,
                )
                generator = ResearchQuestionGenerator(
                    storage=self.storage, llm_client=self.llm
                )
                research_questions = generator.suggest(project_id=project_id)

        # 3. Build prompt context
        themes_text = self._format_themes(literature_map)
        gaps_text = self._format_gaps(literature_map)
        trends_text = self._format_trends(literature_map)
        questions_text = self._format_questions(research_questions)

        user_prompt = OUTLINE_USER_PROMPT_TEMPLATE.format(
            topic=literature_map.topic or "the research area",
            themes_text=themes_text,
            gaps_text=gaps_text,
            trends_text=trends_text,
            questions_text=questions_text,
            target_journal=target_journal or "Not specified",
        )

        # 4. Generate outline via LLM
        outline = self.llm.generate_structured(
            response_model=Outline,
            system_prompt=OUTLINE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        outline.title = literature_map.topic or outline.title
        outline.target_journal = target_journal or literature_map.topic or None

        # Calculate total estimated word count
        total_words = self._calculate_total_words(outline)
        outline.total_estimated_words = total_words

        # 5. Save as artifact and update project's current outline
        artifact_id = self.storage.save_artifact(
            project_id=project_id,
            artifact_type="outline",
            data=outline.model_dump(),
        )
        # Update the project's current_outline_id
        self.storage.update_project_outline(
            project_id=project_id,
            outline_artifact_id=artifact_id,
        )

        return outline

    # ── Internal helpers ──

    def _load_latest_literature_map(self, project_id: str) -> Optional[LiteratureMap]:
        """Load the most recent literature map artifact from storage."""
        artifacts = self.storage.list_artifacts(
            project_id=project_id, artifact_type="literature_map"
        )
        if not artifacts:
            return None
        latest = artifacts[0]
        return LiteratureMap(**latest["data"])

    def _load_latest_questions(self, project_id: str) -> Optional[ResearchQuestionSet]:
        """Load the most recent research questions artifact from storage."""
        artifacts = self.storage.list_artifacts(
            project_id=project_id, artifact_type="research_questions"
        )
        if not artifacts:
            return None
        latest = artifacts[0]
        return ResearchQuestionSet(**latest["data"])

    def _format_themes(self, lit_map: LiteratureMap) -> str:
        """Format themes for the prompt."""
        if not lit_map.themes:
            return "No themes identified."
        lines: list[str] = []
        for theme in lit_map.themes:
            lines.append(
                f"Theme: {theme.name}\n"
                f"  Description: {theme.description}\n"
                f"  Salience: {theme.salience:.2f}\n"
            )
        return "\n".join(lines)

    def _format_gaps(self, lit_map: LiteratureMap) -> str:
        """Format gaps for the prompt."""
        if not lit_map.gaps:
            return "No research gaps identified."
        lines: list[str] = []
        for gap in lit_map.gaps:
            related = ", ".join(gap.related_themes)
            lines.append(
                f"Gap: {gap.description}\n"
                f"  Related themes: [{related}]\n"
                f"  Proposed direction: {gap.proposed_direction or 'Not specified'}\n"
            )
        return "\n".join(lines)

    def _format_trends(self, lit_map: LiteratureMap) -> str:
        """Format trends for the prompt."""
        if not lit_map.key_trends:
            return "No trends identified."
        return "\n".join(f"• {t}" for t in lit_map.key_trends)

    def _format_questions(self, question_set: ResearchQuestionSet) -> str:
        """Format research questions for the prompt."""
        if not question_set.questions:
            return "No research questions provided."
        lines: list[str] = []
        for i, q in enumerate(question_set.questions, 1):
            lines.append(
                f"Q{i}: {q.question}\n"
                f"  Rationale: {q.rationale}\n"
                f"  Feasibility: {q.feasibility.value}\n"
            )
        return "\n".join(lines)

    @staticmethod
    def _calculate_total_words(outline: Outline) -> int:
        """Calculate the total estimated word count from all sections."""
        total = 0
        for section in outline.sections:
            total += _count_section_words(section)
        return total


def _count_section_words(section: Section) -> int:
    """Recursively count estimated words in a section and its subsections."""
    total = section.estimated_word_count or 0
    for sub in section.subsections:
        total += _count_section_words(sub)
    return total
