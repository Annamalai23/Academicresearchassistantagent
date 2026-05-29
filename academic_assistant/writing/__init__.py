"""Writing support workflows for the Academic Research Assistant.

Phase 4: Writing Support
- Outline generation from literature map + research questions
- Style profiling from past papers
"""

from academic_assistant.writing.outline import OutlineGenerator
from academic_assistant.writing.style import StyleLearner

__all__ = [
    "OutlineGenerator",
    "StyleLearner",
]
