"""Literature review workflows for the Academic Research Assistant.

Phase 3: Literature Review Workflows
- Literature review synthesis using LLM + vector search
- Gap analysis from literature
- Research question generation
"""

from academic_assistant.review.questions import ResearchQuestionGenerator
from academic_assistant.review.synthesizer import LiteratureReviewSynthesizer

__all__ = [
    "LiteratureReviewSynthesizer",
    "ResearchQuestionGenerator",
]
