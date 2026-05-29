"""Research question generation from literature review results.

Uses the LiteratureMap (themes, gaps, trends) to generate structured
research questions with rationale, novelty assessment, and methodology suggestions.
"""

from __future__ import annotations

from typing import Optional

from academic_assistant.core.llm import LLMClient
from academic_assistant.core.models import (
    LiteratureMap,
    ResearchQuestionSet,
)
from academic_assistant.core.storage import StorageManager

# ──────────────────────────────────────────────
#  Prompts
# ──────────────────────────────────────────────

QUESTIONS_SYSTEM_PROMPT = (
    "You are an expert research strategist helping a scholar develop novel and impactful "
    "research questions. Based on a literature review (themes, gaps, and trends), "
    "generate well-formed research questions.\n\n"
    "For each question, provide:\n"
    "1. **Question** — A clear, focused, and answerable research question\n"
    "2. **Rationale** — Why this question matters and how it builds on existing work\n"
    "3. **Supporting literature** — Source UUIDs that support this question\n"
    "4. **Novelty assessment** — What makes this question novel or distinct\n"
    "5. **Feasibility** — Assessment of how feasible the question is to address\n"
    "6. **Hypothesis** — A testable hypothesis (if applicable)\n"
    "7. **Methodology suggestions** — Possible approaches to investigate this question\n\n"
    "Ground every question in identified research gaps and themes. "
    "Prioritize questions that are specific, empirically tractable, and fill genuine gaps."
)

QUESTIONS_USER_PROMPT_TEMPLATE = """
Based on the following literature review, generate a set of research questions.

## Topic
{topic}

## Research Themes
{themes_text}

## Research Gaps
{gaps_text}

## Key Trends
{trends_text}

## Instructions
- Generate {num_questions} research questions
- Each question should address one or more identified gaps or build on existing themes
- Provide concrete, actionable methodology suggestions
- Rate feasibility (high/medium/low/unknown)
- Include a testable hypothesis where appropriate
- Reference supporting sources by their UUIDs
"""

# ──────────────────────────────────────────────
#  Generator
# ──────────────────────────────────────────────


class ResearchQuestionGenerator:
    """Generate research questions from a literature review.

    Can work with an existing LiteratureMap artifact or generate one on the fly.
    """

    def __init__(self, storage: StorageManager, llm_client: Optional[LLMClient] = None) -> None:
        self.storage = storage
        self.llm = llm_client or LLMClient()

    def suggest(
        self,
        project_id: str,
        literature_map: Optional[LiteratureMap] = None,
        num_questions: int = 5,
    ) -> ResearchQuestionSet:
        """Generate research questions from the project's literature map.

        Args:
            project_id: The project UUID string.
            literature_map: Optional existing LiteratureMap. If None, loads the
                most recent literature_map artifact from the project.
            num_questions: Number of questions to generate.

        Returns:
            A ResearchQuestionSet with generated questions.
        """
        # Load or use provided literature map
        if literature_map is None:
            literature_map = self._load_latest_literature_map(project_id)
            if literature_map is None:
                # No existing lit review — run one
                from academic_assistant.review.synthesizer import (
                    LiteratureReviewSynthesizer,
                )

                synthesizer = LiteratureReviewSynthesizer(storage=self.storage, llm_client=self.llm)
                literature_map = synthesizer.run(project_id=project_id)

        # Build prompt context
        themes_text = self._format_themes(literature_map)
        gaps_text = self._format_gaps(literature_map)
        trends_text = self._format_trends(literature_map)

        user_prompt = QUESTIONS_USER_PROMPT_TEMPLATE.format(
            topic=literature_map.topic or "the research area",
            themes_text=themes_text,
            gaps_text=gaps_text,
            trends_text=trends_text,
            num_questions=num_questions,
        )

        # Generate questions via LLM
        question_set = self.llm.generate_structured(
            response_model=ResearchQuestionSet,
            system_prompt=QUESTIONS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        question_set.topic = literature_map.topic

        # Save as artifact
        self.storage.save_artifact(
            project_id=project_id,
            artifact_type="research_questions",
            data=question_set.model_dump(),
        )

        return question_set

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

    def _format_themes(self, lit_map: LiteratureMap) -> str:
        """Format themes for the prompt."""
        if not lit_map.themes:
            return "No themes identified."
        lines: list[str] = []
        for theme in lit_map.themes:
            source_ids = ", ".join(str(s) for s in theme.supporting_sources[:5])
            lines.append(
                f"Theme: {theme.name}\n"
                f"  Description: {theme.description}\n"
                f"  Salience: {theme.salience:.2f}\n"
                f"  Sources: [{source_ids}]\n"
            )
        return "\n".join(lines)

    def _format_gaps(self, lit_map: LiteratureMap) -> str:
        """Format gaps for the prompt."""
        if not lit_map.gaps:
            return "No research gaps identified."
        lines: list[str] = []
        for gap in lit_map.gaps:
            related = ", ".join(gap.related_themes)
            source_ids = ", ".join(str(s) for s in gap.supporting_sources[:5])
            lines.append(
                f"Gap: {gap.description}\n"
                f"  Related themes: [{related}]\n"
                f"  Supporting sources: [{source_ids}]\n"
                f"  Proposed direction: {gap.proposed_direction or 'Not specified'}\n"
            )
        return "\n".join(lines)

    def _format_trends(self, lit_map: LiteratureMap) -> str:
        """Format trends for the prompt."""
        if not lit_map.key_trends:
            return "No trends identified."
        return "\n".join(f"• {t}" for t in lit_map.key_trends)
