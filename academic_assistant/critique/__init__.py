"""Critique and validation workflows for the Academic Research Assistant.

Phase 5: Critique & Validation
- Multi-perspective peer review simulation
- Citation checking and claim-evidence validation
"""

from academic_assistant.critique.reviewer import PeerReviewSimulator
from academic_assistant.critique.validator import CitationValidator, ClaimValidator

__all__ = [
    "PeerReviewSimulator",
    "CitationValidator",
    "ClaimValidator",
]
